"""离线复走手册问答、依据不足建单，另用 12 轮在 JSON/SSE 之间切换。"""
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("AGENT_CONVERSATION_DB_PATH", ":memory:")
os.environ.setdefault("AGENT_SUPPORT_DB_PATH", ":memory:")

from fastapi.testclient import TestClient

from app.agent_policy import classify_request
from app.config import Settings
from app.context_builder import build_context_package
from app.conversation_store import ConversationStore
from app.evidence import verify_steps
from app.hybrid_retriever import build_candidates
from app.llm_client import generate_answer
from app.main import app
from app.memory import estimate_tokens, preserve_constraints
from app.prompt_builder import SYSTEM_PROMPT, build_prompt_package, build_user_prompt
from app.support_store import SupportStore
from scripts.evaluate_evidence import summarize


def check_citations():
    record = {"chunk_id": "r1", "product": "设备", "source": "doc", "score": 1,
              "retrieval_type": "semantic", "image_ids": [], "text": "按住按钮打开面板。隐藏文字"}
    package = build_context_package([record], max_text_chars=9)
    visible = package["visible_evidence"]
    def raw(chunk, quote):
        return json.dumps({"answerable": True, "steps": [{"text": "按住按钮。", "chunk_id": chunk, "quote": quote}]})
    assert verify_steps(raw("r1", "按住按钮"), visible)
    assert not verify_steps(raw("r2", "按住按钮"), visible)
    assert not verify_steps(raw("r1", "隐藏文字"), visible)
    assert not verify_steps(raw("r1", "并不存在的原文"), visible)
    assert not verify_steps('{"answer":"无来源结论"}', visible)
    assert not verify_steps('{"answerable":false,"steps":[]}', visible)

    # 用 SDK 的响应形状走真实解析分支；这里的 client 是本地替身。
    prompt = build_prompt_package("如何打开面板？", package)
    choice = SimpleNamespace(message=SimpleNamespace(content=raw("r1", "按住按钮")), finish_reason="stop")
    response = SimpleNamespace(choices=[choice], usage=None)
    provider = Settings(_env_file=None, llm_provider="openai_compatible", llm_model="test")
    with patch("app.llm_client._get_client") as client:
        client.return_value.chat.completions.create.return_value = response
        assert generate_answer(prompt, provider).citations[0]["chunk_id"] == "r1"
        choice.message.content = raw("r1", "隐藏文字")
        denied = generate_answer(prompt, provider)
        assert not denied.citations and not denied.image_ids
    assert classify_request("我不要退款，只想问表带怎么换").action == "search_knowledge"
    assert classify_request("我要退款").handoff_required
    state = {"product": "电钻", "model": "DCB112", "constraint": "不拆电池"}
    corrected = preserve_constraints("请拆电池，使用 DCB107", "有没有其他办法？", state)
    assert "DCB112" in corrected and "不拆电池" in corrected and "DCB107" not in corrected


def check_rankings():
    common = {"chunk_id": "both", "product": "设备"}
    term = {"chunk_id": "word", "product": "设备"}
    with (
        patch("app.hybrid_retriever.semantic_search", return_value=[common, common]) as dense,
        patch("app.hybrid_retriever.search_records", return_value=[term]) as lexical,
    ):
        data = build_candidates("补全的问句", original_query="原始问句")
        assert {call.args[0] for call in dense.call_args_list} == {"补全的问句", "原始问句"}
        assert {call.args[1] for call in lexical.call_args_list} == {"补全的问句", "原始问句"}
        # 四个榜单，两个榜单排名第一；同榜重复的片段只计一次。
        assert {r["chunk_id"]: r["score"] for r in data} == {"both": 0.5, "word": 0.5}
        dense.reset_mock()
        build_candidates("同一句", original_query="同一句")
        dense.assert_called_once()

    allow, reject = "respond_with_knowledge", "handoff_to_human"
    rows = [{"answerable": has_gold, "rank": rank, "action": action} for has_gold, rank, action in
            [(True, 3, allow), (True, None, reject), (False, None, allow), (False, None, reject)]]
    metrics = summarize(rows)
    assert metrics["hit_at_3"] == 0.5 and metrics["mrr_at_20"] == 1 / 6
    assert metrics["false_reject_rate"] == metrics["wrong_allow_rate"] == 0.5


def walk():
    settings = Settings(_env_file=None, llm_provider="mock", llm_model="mock", routing_mode="rules",
                        history_token_budget=192, query_rewrite_enabled=False)
    store, tickets = ConversationStore(max_turns=6), SupportStore()
    client = TestClient(app)
    session = "memory-walk"
    turns = [
        "我的电钻充电器型号是 DCB107，电池过冷时能继续充电吗？",
        "黄色指示灯亮起时，红色指示灯也会闪吗？",
        "好的，谢谢。",
        "如果换一块电池还是这样，说明充电器有什么问题？",
        "那等电池温度恢复以后会自动充电吗？",
        "明白了。",
        "如果充电器检测到电池过热，应该怎样处理？",
        "充电过程暂停时要更换充电器吗？",
        "我刚才说的那款充电器，黄色指示灯什么时候熄灭？",
        "我重新看过标签，不是 DCB107，是 DCB112。它也会过热延迟吗？",
        "换个设备，现在问手环。换表带时，扁平按钮应该向哪个方向滑动？",
        "另一侧也要重复拆卸吗？",
    ]
    counts = {"six_turns_estimate": 0, "layered_estimate": 0}
    with (
        patch("app.main.conversation_store", store), patch("app.main.support_store", tickets),
        patch("app.main.settings", settings), patch("app.services.chat_service.get_settings", return_value=settings),
        patch("app.services.chat_service.build_prompt_package", wraps=build_prompt_package) as builder,
    ):
        for i, question in enumerate(turns, 1):
            raw_history, prefix = store.get_context(session)
            req = {"question": question, "session_id": session}
            if i % 2:
                data = client.post("/v1/chat", json=req).json()["data"]
            else:
                stream = client.post("/v1/chat/stream", json=req)
                done = next(b for b in stream.text.split("\n\n") if b.startswith("event: done"))
                data = json.loads(done.split("data: ", 1)[1])
                assert data["status"] == "ok"
            assert store.get_history(session)[-1]["question"] == question
            assert len(store.get_history(session)) == min(i, 6)
            opts = builder.call_args.kwargs
            context = opts["context_package"]
            previous_prompt = build_user_prompt(question, context["context"], context["image_ids"],
                                                settings.max_answer_images, raw_history, context["image_groups"])
            counts["six_turns_estimate"] += estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(previous_prompt) + 32
            counts["layered_estimate"] += data["metrics"]["estimated_input_tokens"]
            if i == 9:
                assert all("DCB107" not in t["question"] for t in raw_history)
                assert prefix["summary"] and opts["state"]["model"] == "DCB107"
                assert "DCB107" in build_prompt_package(**opts)["user_prompt"]
            if i == 10:
                assert opts["state"]["model"] == "DCB112"
            if i >= 11:
                assert opts["state"]["product"] == "健身追踪器" and "model" not in opts["state"]
                assert "DCB107" not in build_prompt_package(**opts)["user_prompt"]

        supported = client.post("/v1/chat", json={"question": "换手环表带时，扁平按钮应该向哪个方向滑动？"}).json()["data"]
        assert supported["agent"]["action"] == "respond_with_knowledge"
        assert any(c["chunk_id"] == "fitness_tracker_0013" and "向表带方向滑动" in c["quote"] for c in supported["citations"])
        unsupported = client.post("/v1/chat", json={"question": "相机下一版固件的具体发布日期是哪天？"}).json()["data"]
        assert unsupported["agent"]["handoff_reason"] == "insufficient_knowledge_evidence"
        assert not unsupported["citations"] and not unsupported["images"]
        assert client.get("/v1/tickets/" + unsupported["agent"]["ticket_id"]).json()["status"] == "open"
        assert store.clear(session) and store.get_context(session) == ([], {})
    store.close()
    tickets.close()
    return counts


def main():
    check_citations()
    check_rankings()
    print("12 轮同证据、同生成指令的输入估算；近期历史预算 192：", walk())


if __name__ == "__main__":
    main()
