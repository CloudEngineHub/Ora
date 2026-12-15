"""Flexible answer extraction for BLINK (all 14 subtasks).

The upstream ``blink`` extractor anchors ``re.match`` at the string start, so a
verbose answer like "Answer: B\\n\\nReasoning: ..." extracts the "A" of "Answer"
(not the chosen "B") and a "Based on ..." prefix extracts "B". Both mis-score
chain-of-thought outputs. This flex variant reads the option letter from anywhere
in the response while rejecting capitals that merely begin a prose word.
"""

import re
from typing import Any, Dict, List, Optional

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


def blink_doc_to_text(doc: dict[str, Any], lmms_eval_specific_kwargs: Optional[dict[str, Any]] = None) -> str:
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}
    num_choices = len(doc["choices"])
    choice_letters = ", ".join([chr(65 + i) for i in range(num_choices)])
    return lmms_eval_specific_kwargs.get("pre_prompt", "").format(choice_letters) + doc["prompt"]


def blink_doc_to_visual(doc: dict) -> list:
    image_keys = [k for k in doc.keys() if re.match(r"^image_\d+$", k)]
    return [doc[k].convert("RGB") for k in image_keys if doc[k] is not None]


def process_results(doc: Dict, result: List[str]) -> Dict[str, Dict]:
    grounded_output = doc["answer"].strip("()")
    pred_letter = _extract_answer_letter(result[0])
    entry = {
        "id": doc["idx"],
        "gt_content": grounded_output,
        "pred_parsed": pred_letter,
        "pred": result[0],
        "sub_task": doc["sub_task"],
        "is_correct": pred_letter == grounded_output,
    }
    return {"blink_acc": entry}


def blink_aggregate_results(results: List[Dict]):
    total = len(results)
    correct = sum(1 for r in results if r["is_correct"])
    return correct / total if total else 0
