"""同一份手工标签，分别统计最终证据排名和业务放行结果。"""
import argparse
import hashlib
import json
from pathlib import Path

from app.agent_policy import classify_request, review_evidence
from app.config import PROJECT_ROOT, Settings, get_settings
from app.services.chat_service import answer_question

CASES = PROJECT_ROOT / "data/evaluation/evidence_cases.json"
BASELINE = CASES.parent / "baselines/evidence_mock.json"


def evaluate(case, settings):
    decision = classify_request(case["question"])
    result = {}
    if decision.action == "search_knowledge":
        result = answer_question(
            case["question"], settings=settings, conversation_history=case.get("history", [])
        )
        decision = review_evidence(decision, result)
    ids = [record["chunk_id"] for record in result.get("references", [])][:20]
    gold = case["gold_chunk_ids"]
    rank = next((i for i, item in enumerate(ids, 1) if item in gold), None)
    return {
        "id": case["case_id"], "category": case["category"], "answerable": bool(gold),
        "rank": rank, "top_ids": ids, "action": decision.action,
        "answer": decision.response_message or result.get("answer", ""),
        "citations": result.get("citations", []),
    }


def summarize(rows):
    positive = [row for row in rows if row["answerable"]]
    negative = [row for row in rows if not row["answerable"]]
    hits = sum(0 < (row["rank"] or 21) <= 3 for row in positive)
    rejected = sum(row["action"] != "respond_with_knowledge" for row in positive)
    allowed = sum(row["action"] == "respond_with_knowledge" for row in negative)
    return {
        "answerable": len(positive), "unsupported": len(negative),
        "hits_at_3": hits, "hit_at_3": hits / len(positive),
        "mrr_at_20": sum(1 / r["rank"] for r in positive if r["rank"]) / len(positive),
        "wrong_allows": allowed, "wrong_allow_rate": allowed / len(negative),
        "false_rejects": rejected, "false_reject_rate": rejected / len(positive),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="使用本机配置的付费模型")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts/evaluation/evidence.json")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    args = parser.parse_args()
    settings = get_settings() if args.live else Settings(
        _env_file=None, llm_provider="mock", llm_model="mock", query_rewrite_enabled=False
    )
    if args.live and settings.llm_provider == "mock":
        parser.error("--live 需要已经配置的真实文本模型。")
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256(json.dumps(cases, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    rows, errors = [], []
    for case in cases:
        try:
            rows.append(evaluate(case, settings))
        except Exception as error:
            errors.append({"id": case["case_id"], "type": type(error).__name__, "detail": str(error)})
    report = {
        "case_sha256": fingerprint, "provider": settings.llm_provider, "model": settings.llm_model,
        "query_rewrite_enabled": settings.query_rewrite_enabled, "routing_mode": "rules",
        "metrics": None if errors else summarize(rows), "cases": rows, "errors": errors,
    }
    if args.baseline.exists() and args.baseline.resolve() != args.output.resolve():
        before = json.loads(args.baseline.read_text(encoding="utf-8"))
        keys = ("case_sha256", "provider", "model", "query_rewrite_enabled", "routing_mode")
        if not errors and before.get("metrics") and all(before.get(key) == report[key] for key in keys):
            report["before"] = before["metrics"]
            print("before:", report["before"])
        else:
            print("Baseline configuration differs; reporting this run separately.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("run:", report["metrics"])
    print(args.output)
    if errors:
        raise SystemExit(f"{len(errors)} 个调用失败，明细在报告中，本轮不计分。")


if __name__ == "__main__":
    main()
