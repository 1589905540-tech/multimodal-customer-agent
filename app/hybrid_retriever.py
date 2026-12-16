from concurrent.futures import ThreadPoolExecutor
from typing import Any

from app.retriever import (
    KNOWLEDGE_RECORDS,
    detect_product,
    mentioned_models,
    model_chunks,
    search_records,
)
from app.semantic_retriever import semantic_search

"""RAG检索模块：混合检索：语义检索+关键词检索+上下文窗口扩展"""
# 建立“chunk_id → 记录位置”的映射。
# 以后根据chunk_id查位置时，不需要重复遍历整个列表。
# 索引映射
POSITION_BY_CHUNK_ID = {
    record["chunk_id"]: index for index, record in enumerate(KNOWLEDGE_RECORDS)
}

def build_candidates(
    query: str,
    semantic_top_k: int = 10,
    preferred_product: str | None = None,
    product_bonus: float = 0.15,
    original_query: str | None = None,
    target_product: str | None = None,
    active_model: str | None = None,
) -> list[dict[str, Any]]:
    """每个问题走两路召回，同一块在多个榜单靠前时，RRF 分数更高。"""
    product = target_product or detect_product(original_query if original_query is not None else query)

    models = mentioned_models(original_query or query) or ([active_model] if active_model else [])
    exact = model_chunks(models)
    if exact and not product:
        products = {KNOWLEDGE_RECORDS[POSITION_BY_CHUNK_ID[c]]["product"] for c in exact}
        if len(products) == 1:
            product = products.pop()
    # 小库取两倍候选深度：某一路排在 20 名外的片段也有机会融合。
    depth = semantic_top_k * 2
    rrf_k = 4  # 短榜单重视靠前名次，单路第一名仍有机会进入前三。

    def retrieve_lists(text: str):
        dense = semantic_search(text, top_k=depth * (3 if product else 1))
        lexical = search_records(KNOWLEDGE_RECORDS, text)
        lists = []
        for channel, records in (("semantic", dense), ("keyword", lexical)):
            if product:
                records = [r for r in records if r["product"] == product]
            if exact:
                # 明确型号时先排写有该型号的块，通用说明仍可补充。
                records = sorted(records, key=lambda r: r["chunk_id"] in exact, reverse=True)
            lists.append((channel, records[:depth]))
        return lists

    queries = list(dict.fromkeys(text for text in (query, original_query) if text))
    if len(queries) == 2:
        with ThreadPoolExecutor(max_workers=2) as pool:
            lists = [item for pair in pool.map(retrieve_lists, queries) for item in pair]
    else:
        lists = retrieve_lists(query)

    candidates = {}
    channels: dict[str, set[str]] = {}
    for channel, records in lists:
        seen = set()
        for rank, record in enumerate(records, 1):
            chunk_id = record["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            if chunk_id not in candidates:
                candidates[chunk_id] = dict(record, score=0.0)
                channels[chunk_id] = set()
            candidates[chunk_id]["score"] += 1 / (rrf_k + rank)
            channels[chunk_id].add(channel)

    for chunk_id, candidate in candidates.items():
        # 缩放到 0–1 后，同一套相邻块惩罚和视觉提示加分仍可使用。
        candidate["score"] *= (rrf_k + 1) / len(lists)
        candidate["retrieval_type"] = "+".join(sorted(channels[chunk_id]))
        if preferred_product and candidate["product"] == preferred_product:
            candidate["score"] += product_bonus
            candidate["retrieval_type"] += "+product_hint"
    return sorted(candidates.values(), key=lambda r: r["score"], reverse=True)


def expand_context(
    seeds: list[dict[str, Any]],
    window_size: int = 1,
    neighbor_penalty: float = 0.05,
    max_results: int = 15,
) -> list[dict[str, Any]]:
    """给候选知识补充统一手册中的相邻记录。"""

    # 空字典,存放原始种子+扩展出来的邻居chunk,同样用chunk_id做key去重
    expanded = {}

    # 先保存直接检索到的种子记录
    for seed in seeds:
        expanded[seed["chunk_id"]] = seed.copy()

    # 再补充每条种子前后的相邻记录
    # 遍历每一条种子记录，通过我们最开始建立的`POSITION_BY_CHUNK_ID`索引，拿到这条种子在全局知识库列表的下标。
    for seed in seeds:
        seed_index = POSITION_BY_CHUNK_ID[seed["chunk_id"]]

        start_index = max(
            0,
            seed_index - window_size,
        )
        end_index = min(
            len(KNOWLEDGE_RECORDS),
            seed_index + window_size + 1,
        )  # 切片 range 是左闭右开，所以要 + 1

        for index in range(start_index, end_index):
            record = KNOWLEDGE_RECORDS[index]

            # 1必须是同一个手册文件才扩展;2必须属于同一个产品。
            if (
                record["source"] != seed["source"]
                or record["product"] != seed["product"]
            ):
                continue

            chunk_id = record["chunk_id"]

            # 如果这个 chunk 已经存在 expanded 字典，说明它本身就是种子，直接跳过，**不要覆盖原始种子的分数**。
            if chunk_id in expanded:
                continue
            # 距离种子片段有多远
            distance = abs(index - seed_index)
            # copy 邻居记录，不修改原始知识库
            neighbor = record.copy()
            # 邻居打分逻辑：`种子分数 − 惩罚系数 ×距离`。离种子越远扣得越多。
            neighbor["score"] = seed["score"] - neighbor_penalty * distance
            # 标记来源：这个片段是哪个种子的邻居扩展出来的，方便调试看结果来源。
            neighbor["retrieval_type"] = f"neighbor_of:{seed['chunk_id']}"
            # 存入expanded字典
            expanded[chunk_id] = neighbor

    # 把【种子记录 + 扩展邻居】全部拿出来，按照 score 再次降序排序。
    ranked_results = sorted(
        expanded.values(),
        key=lambda record: record["score"],
        reverse=True,
    )

    # 前三条留给直接命中的证据，邻居用于补全操作步骤。
    leading_ids = {seed["chunk_id"] for seed in seeds[:3]}
    ranked_results = seeds[:3] + [r for r in ranked_results if r["chunk_id"] not in leading_ids]

    # 只把接口真正需要的字段返回出去。
    public_results = []

    # 列表切片，只取前 max_results 条，截断多余结果。
    for record in ranked_results[:max_results]:
        # 手动构造字典，过滤掉内部临时字段，只对外输出需要的字段。
        public_results.append(
            {
                "chunk_id": record["chunk_id"],
                "product": record["product"],
                "text": record["text"],
                "image_ids": record["image_ids"],
                "source": record["source"],
                # 分数保留6位小数
                "score": round(
                    float(record["score"]),
                    6,
                ),
                "retrieval_type": record["retrieval_type"],
            }
        )
    return public_results


def hybrid_search(
    query: str,
    semantic_top_k: int = 20,
    seed_top_k: int = 10,
    window_size: int = 1,
    max_results: int = 20,
    preferred_product: str | None = None,
    product_bonus: float = 0.15,
    original_query: str | None = None,
    target_product: str | None = None,
    active_model: str | None = None,
) -> list[dict[str, Any]]:
    """执行完整的混合检索流程"""
    # 调用`build_candidates`做语义 + 关键词混合召回打分
    candidates = build_candidates(
        query,
        semantic_top_k=semantic_top_k,
        preferred_product=preferred_product,
        product_bonus=product_bonus,
        original_query=original_query,
        target_product=target_product,
        active_model=active_model,
    )

    # 切片取前`seed_top_k`条，作为种子集合
    seeds = candidates[:seed_top_k]

    # 调用`expand_context`做同手册相邻片段扩展、二次排序、字段过滤截断
    results = expand_context(
        seeds,
        window_size=window_size,
        max_results=max_results,
    )

    return results


if __name__ == "__main__":
    test_questions = [
        "我的DCB107充电器指示灯闪烁是什么意思？",
        "电钻电池温度太高时为什么不能马上充电？",
        "健身追踪器有其他尺寸的表带可以更换吗？",
    ]

    for question in test_questions:
        print("\n========================================")
        print("问题：", question)

        results = hybrid_search(question)

        for rank, record in enumerate(
            results,
            start=1,
        ):
            preview = record["text"][:100].replace(
                "\n",
                " ",
            )

            print(f"\n第{rank}名")
            print(f"score:{record['score']:.4f}")
            print("chunk_id:", record["chunk_id"])
            print(
                "retrieval_type:",
                record["retrieval_type"],
            )
            print("text:", preview)
            print("image_ids:", record["image_ids"])
