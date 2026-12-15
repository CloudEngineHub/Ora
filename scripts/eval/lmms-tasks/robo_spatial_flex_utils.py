"""RoboSpatial wrappers that score malformed point JSON as an incorrect answer."""

from __future__ import annotations

import json
import math
import re

_FENCED_JSON = re.compile(r"```(?:\w+)?\n(?P<payload>.*?)```", re.DOTALL)


def _sanitize_point_json(text: str) -> str:
    match = _FENCED_JSON.search(text)
    if match is None:
        return text
    try:
        data = json.loads(match.group("payload").strip())
    except json.JSONDecodeError:
        return text
    valid = []
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            point = item.get("point_2d")
            if (
                isinstance(point, list)
                and len(point) == 2
                and all(type(value) in (int, float) and math.isfinite(value) for value in point)
            ):
                valid.append(item)
    start, end = match.span("payload")
    return f"{text[:start]}{json.dumps(valid)}{text[end:]}"


def _upstream():
    from lmms_eval.tasks.robo_spatial import utils

    return utils


def process_docs(dataset):
    return _upstream().robo_spatial_process_docs(dataset)


def doc_to_visual(doc, lmms_eval_specific_kwargs=None):
    return _upstream().robo_spatial_doc_to_visual(doc, lmms_eval_specific_kwargs)


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    return _upstream().robo_spatial_doc_to_text(doc, lmms_eval_specific_kwargs)


def doc_to_target(doc):
    return _upstream().robo_spatial_doc_to_answer(doc)


def process_results(doc, result):
    upstream = _upstream()
    answer = upstream.remove_think(result[0])
    return upstream.robo_spatial_process_results_generation(doc, [_sanitize_point_json(answer)])


def aggregate_score(results, args):
    return _upstream().robo_spatial_aggregate_score(results, args)
