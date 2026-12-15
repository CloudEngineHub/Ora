"""Flexible answer extraction for CV-Bench (2D + 3D).

The upstream ``cv_bench`` extractor anchors ``re.match`` at the string start, so a
verbose answer like "The correct choice is (A) ..." extracts the "T" of "The" and
scores zero. Fine-tuned / co-trained models routinely emit such chain-of-thought
prefixes. This flex variant reads the option letter from anywhere in the response
while rejecting capitals that merely begin a prose word.
"""

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional

# Option labels are UPPERCASE standalone tokens (CV-Bench uses A-E). The
# ``(?![a-zA-Z])`` guard rejects a capital that begins a prose word — "Based" -> B,
# "Since" -> S — which an anchored match mis-extracts from verbose answers. The
# keyword prefix is case-insensitive via inline ``(?i:...)``. Ordered; first wins.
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


def cv_bench_doc_to_text(doc: dict[str, Any], lmms_eval_specific_kwargs: Optional[dict[str, Any]] = None) -> str:
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}
    num_choices = len(doc["choices"])
    choice_letters = ", ".join([chr(65 + i) for i in range(num_choices)])
    return lmms_eval_specific_kwargs.get("pre_prompt", "").format(choice_letters) + "\n" + doc["prompt"]


def cv_bench_doc_to_visual(doc: dict) -> list:
    return [doc["image"].convert("RGB")]


def process_results(doc: Dict, result: List[str]) -> Dict[str, Dict]:
    grounded_output = doc["answer"].strip("()")
    pred_letter = _extract_answer_letter(result[0])
    entry = {
        "id": doc["idx"],
        "gt_content": grounded_output,
        "pred_parsed": pred_letter,
        "pred": result[0],
        "type": doc["type"],
        "task": doc["task"],
        "source": doc["source"],
        "is_correct": pred_letter == grounded_output,
    }
    return {"cv_bench_acc": entry}


def cv_bench_aggregate_results(results: List[Dict]):
    # Official CV-Bench score: mean of the 2D average (ADE20K, COCO) and 3D (Omni3D).
    source_samples = defaultdict(list)
    for elem in results:
        source_samples[elem["source"]].append(elem["is_correct"])
    acc = {src: sum(s) / len(s) for src, s in source_samples.items()}
    official = {"ADE20K", "COCO", "Omni3D"}
    if official.issubset(acc):
        return 0.5 * ((acc["ADE20K"] + acc["COCO"]) / 2 + acc["Omni3D"])
    # A source is absent only under --limit / subset runs; fall back to plain
    # accuracy so the run still reports a number instead of KeyError-ing.
    return sum(r["is_correct"] for r in results) / len(results) if results else 0.0
