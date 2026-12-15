"""Flexible answer extraction for EmbSpatial-Bench.

The upstream ``embspatial`` extractor anchors ``re.match`` at the string start, so a
verbose answer like "The correct choice is (A) ..." extracts the "T" of "The" and
scores zero. This flex variant reads the option letter from anywhere in the response
while rejecting capitals that merely begin a prose word.
"""

import logging
import re
from typing import Any, Dict, List, Optional

eval_logger = logging.getLogger("lmms-eval")

# See cv_bench_flex_utils for the rationale behind the uppercase-only guard.
_LET = r"([A-H])(?![a-zA-Z])"
_FLEX_PATTERNS = [
    re.compile(r"(?i:(?:correct\s+)?(?:answer|choice|option)\s*(?:is|:|=)\s*[:\-]?\s*)\(?" + _LET),
    re.compile(r"\(([A-H])\)"),
    re.compile(r"^\s*\(?" + _LET, re.MULTILINE),
]


def _extract_answer_letter(text: str) -> str:
    text = text.strip().strip('"')
    m = re.fullmatch(r"\(?([A-H])\)?[\.\s]*", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    for pat in _FLEX_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).upper()
    return ""


def embspatial_doc_to_text(doc: dict[str, Any], lmms_eval_specific_kwargs: Optional[dict[str, Any]] = None) -> str:
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}
    options = doc["answer_options"]
    options_string = "\n".join(f"{chr(65 + i)}) {item}" for i, item in enumerate(options))
    return lmms_eval_specific_kwargs.get("pre_prompt", "") + doc["question"] + "\n" + options_string


def embspatial_doc_to_visual(doc: dict) -> list:
    return [doc["image"].convert("RGB")]


DATA_SOURCES = ["ai2thor", "mp3d", "scannet"]


def process_results(doc, results):
    choices = ["A", "B", "C", "D"]
    grounded_output = choices[doc["answer"]]
    pred_letter = _extract_answer_letter(results[0])
    entry = {
        "id": doc["question_id"],
        "gt_content": grounded_output,
        "pred": results[0],
        "sub_task": doc["relation"],
        "is_correct": pred_letter == grounded_output,
        "data_source": doc.get("data_source", "unknown"),
    }
    result = {"embspatial_acc": entry}
    for src in DATA_SOURCES:
        result[f"{src}_accuracy"] = entry
    return result


def embspatial_aggregate_results(results: List[Dict]):
    total = len(results)
    correct = sum(1 for r in results if r["is_correct"])
    return correct / total if total else 0


def _aggregate_by_source(results, target_source: str) -> float:
    scores = [1 if r["is_correct"] else 0 for r in results if r.get("data_source") == target_source]
    return sum(scores) / len(scores) if scores else 0.0


def embspatial_aggregate_ai2thor_accuracy(results):
    return _aggregate_by_source(results, "ai2thor")


def embspatial_aggregate_mp3d_accuracy(results):
    return _aggregate_by_source(results, "mp3d")


def embspatial_aggregate_scannet_accuracy(results):
    return _aggregate_by_source(results, "scannet")
