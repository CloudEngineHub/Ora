"""Flexible answer extraction for RealWorldQA — handles 'The answer is: B' style outputs."""

import re

_EXTRACT_PATTERNS = [
    re.compile(r"^\s*([A-Z])[\.\s\)]", re.IGNORECASE),
    re.compile(r"^\s*([A-Z])\s*$", re.IGNORECASE),
    re.compile(r"answer\s*(?:is)?[:\s]+([A-Z])\b", re.IGNORECASE),
    re.compile(r"\b([A-Z])\s*\.\s", re.IGNORECASE),
]


def _extract_letter(text: str) -> str | None:
    for pattern in _EXTRACT_PATTERNS:
        m = pattern.search(text)
        if m:
            return m.group(1).upper()
    return None


def realworldqa_doc_to_visual(doc):
    return [doc["image"].convert("RGB")]


def realworldqa_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}
    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")
    question = doc["question"].strip()
    return f"{pre_prompt}{question}{post_prompt}"


def process_results(doc, results):
    target = doc["answer"].strip().upper()
    pred = results[0].strip()
    extracted = _extract_letter(pred)
    if extracted is not None and extracted == target[0]:
        return {"flex_match": 1.0}
    # Fallback: exact match on full text
    if pred.lower().strip().rstrip(".") == doc["answer"].lower().strip():
        return {"flex_match": 1.0}
    return {"flex_match": 0.0}
