"""近期保留原话，旧轮只摘录用户描述；当前设备状态独立保存。"""
import re

from app.retriever import MODEL_CODE, detect_product, mentioned_models

NEGATION = re.compile(r"(?:不是|不要|不用|不能|无法|没有|不亮|不闪|不支持|不需要|不想|不开|不充电)[^，。！？；,\n]{0,32}")
FAULT = re.compile(r"不亮|无法充电|不能充电|不充电|闪烁|漏水|卡住|异响|不工作|过热|报错")
SMALL_TALK = re.compile(r"^(?:嗯+|好的?|明白了?|谢谢(?:你)?|收到|你好|稍等|在吗|再见)[呀啊哦啦呢了。！？，,.！!？? ]*$")


def estimate_tokens(text: str) -> int:
    """本地文本预算估算，中文按字、连续 ASCII 按约 3 字符计一个 token。"""
    return sum((len(part) + 2) // 3 if part.isascii() else 1
               for part in re.findall(r"[\x00-\x7f]+|[^\x00-\x7f]", text))


def advance_state(previous: dict, question: str) -> dict:
    state = previous.copy()
    # “不是相机，是手环”只把肯定部分当作当前产品。
    affirmed = re.sub(r"(?:不是|并非)[^，,。！？；\n]*", " ", question)
    product = detect_product(affirmed)
    codes = set(mentioned_models(question))
    model = next(iter(codes)) if len(codes) == 1 else ""
    if (product and product != state.get("product")) or (model and model != state.get("model")):
        state = {"product": product or state.get("product", "")}
    if product:
        state["product"] = product
    if model:
        state["model"] = model
    elif state.get("model") and re.search(r"(?:不是|并非)\s*" + re.escape(state["model"]), question, re.I):
        state.pop("model")
    for clause in re.split(r"[，。！？；,\n]", question):
        if any(word in clause for word in ("如果", "假如", "是否", "会不会", "万一", "吗")):
            continue
        for match in FAULT.finditer(clause):
            if not re.search(r"(?:不是|没有|并非)\s*$", clause[:match.start()]):
                state["fault"] = match.group()
    clauses = [c.strip() for c in re.split(r"[，。！？；,\n]", question) if NEGATION.search(c)]
    if clauses:
        state["constraint"] = "，".join(clauses)[:120]
    if question.strip() and not SMALL_TALK.fullmatch(question.strip()):
        state["request"] = question[:100]
    return state


def summarize(summary: str, question: str) -> str:
    """只保留旧用户消息中的短摘录，避免把客服回复当作用户确认的事实。"""
    if SMALL_TALK.fullmatch(question.strip()):
        return summary
    items = [item for item in summary.split("\n") if item]
    excerpt = " ".join(question.split())[:64]
    if excerpt and excerpt not in items:
        items.append(excerpt)
    return "\n".join(items[-3:])


def select_topic(history: list, memory: dict, question: str):
    state = memory.get("state", {})
    summary = memory.get("summary", "")
    start = 0
    for index, message in enumerate([t["question"] for t in history] + [question]):
        updated = advance_state(state, message)
        if any(state.get(k) and state.get(k) != updated.get(k) for k in ("product", "model")):
            start, summary = index, ""
        state = updated
    return history[start:], summary, state


def pack_history(turns: list, summary: str, state: dict, budget: int):
    labels = {"product": "产品", "model": "型号", "fault": "现象", "constraint": "用户限定", "request": "当前诉求"}
    facts = "；".join(f"{label}={state[key]}" for key, label in labels.items() if state.get(key))
    recent = list(turns)
    while True:
        notes = "\n".join(s for s in (facts, "早期记录：" + summary if summary else "") if s)
        text = "\n".join(f"用户：{t['question']}\n客服：{t['answer']}" for t in recent)
        if estimate_tokens(notes + "\n" + text) <= budget:
            return recent, notes
        if recent:
            summary = summarize(summary, recent.pop(0)["question"])
        elif summary:
            summary = "\n".join(summary.splitlines()[1:])
        else:
            return [], "；".join(f"{labels[k]}={state[k]}" for k in ("product", "model", "constraint") if state.get(k))


def preserve_constraints(query: str, question: str, state: dict) -> str:
    """改写遗漏型号或把否定说反时，把用户原话放回查询。"""
    anchors = [state.get("product", ""), state.get("model", "")]
    anchors.extend(MODEL_CODE.findall(question))
    constraint = state.get("constraint", "")
    if constraint:
        anchors.append(constraint)
    allowed = set(mentioned_models(question))
    if state.get("model"):
        allowed.add(state["model"].upper())
    if any(code not in allowed for code in mentioned_models(query)):
        query = question
    clauses = re.split(r"[，。！？；,\n]", question)
    anchors.extend(clause.strip() for clause in clauses if NEGATION.search(clause))
    missing = [s for s in dict.fromkeys(anchors) if s and s.casefold() not in query.casefold()]
    if any(NEGATION.search(s) for s in missing):
        # 已改变极性时丢弃冲突的模型措辞。
        query = question
        missing = [s for s in (state.get("product"), state.get("model"), constraint) if s and s.casefold() not in query.casefold()]
    return " ".join([query, *missing])
