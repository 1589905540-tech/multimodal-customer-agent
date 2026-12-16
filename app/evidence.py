"""只有每一步都引用了本次 Prompt 中的一段原文，才把步骤交给用户。"""
import re

from pydantic import BaseModel, Field, ValidationError

from app.retriever import extract_keywords, query_terms


class CitedStep(BaseModel):
    text: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class GroundedAnswer(BaseModel):
    answerable: bool = Field(strict=True)
    steps: list[CitedStep]
    image_ids: list[str] = Field(default_factory=list)


INSUFFICIENT = "当前手册资料不足，需要由人工客服进一步确认。"


def verify_steps(raw: str, visible: dict[str, str]) -> list[CitedStep]:
    try:
        draft = GroundedAnswer.model_validate_json(raw)
    except ValidationError:
        return []
    if not draft.answerable or not draft.steps:
        return []
    for step in draft.steps:
        if not step.text.strip() or not step.quote.strip() or step.quote not in visible.get(step.chunk_id, ""):
            return []
    return draft.steps


def mock_grounded_answer(question: str, visible: dict[str, str], image_ids: list[str]) -> str:
    """离线演示只摘原句。字面覆盖率仅用于 Mock，不代替真实模型判断。"""
    words = extract_keywords(question)
    pairs = {w for w in words if len(w) == 2 or w.isascii()}
    best_score, best_step = 0.0, None
    for chunk_id, body in visible.items():
        for sentence in re.split(r"(?<=[。！？])|\n+", body):
            quote = sentence.strip()
            if len(quote) < 6:
                continue
            score = len(pairs & query_terms(quote)) / max(1, len(pairs))
            if score > best_score:
                best_score = score
                best_step = CitedStep(text=quote, chunk_id=chunk_id, quote=quote)
    steps = [best_step] if best_step is not None and best_score >= 0.25 else []
    return GroundedAnswer(answerable=bool(steps), steps=steps, image_ids=image_ids if steps else []).model_dump_json()
