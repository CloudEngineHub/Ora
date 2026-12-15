"""CPU tests for stable lmms-eval automation output."""

from __future__ import annotations

import json

import pytest

from scripts.eval.publish_lmms_result import (
    SCHEMA,
    normalize_metrics,
    publish,
    validate_sample_counts,
)


def test_normalize_metrics_selects_declared_values_and_flattens_dicts():
    results = {
        "erqa": {
            "alias": "erqa",
            "erqa_acc,none": 0.4625,
            "erqa_acc_stderr_clt,none": 0.01,
        },
        "robo_spatial_all": {
            "robo_spatial_score,none": {
                "overall": 0.4,
                "context": 0.1,
            }
        },
    }
    declarations = {
        "benchmark_group": {"group_acc": True},
        "erqa": {"erqa_acc": True},
        "robo_spatial_all": {"robo_spatial_score": True},
    }
    results["benchmark_group"] = {"group_acc,none": 0.5}

    assert normalize_metrics(results, declarations, {"erqa", "robo_spatial_all"}) == {
        "benchmark_group/group_acc": 0.5,
        "erqa/erqa_acc": 0.4625,
        "robo_spatial_all/robo_spatial_score/context": 0.1,
        "robo_spatial_all/robo_spatial_score/overall": 0.4,
    }


def test_normalize_metrics_rejects_empty_numeric_result():
    with pytest.raises(ValueError, match="tasks have no declared finite numeric metric"):
        normalize_metrics({"task": {"submission,none": "N/A"}}, {"task": {"submission": True}}, {"task"})


def test_normalize_metrics_rejects_one_missing_task_in_mixed_suite():
    with pytest.raises(ValueError, match="broken"):
        normalize_metrics(
            {"valid": {"acc,none": 0.5}, "broken": {"acc,none": "N/A"}},
            {"valid": {"acc": True}, "broken": {"acc": True}},
            {"valid", "broken"},
        )


def test_sample_counts_require_full_coverage_unless_partial_is_explicit():
    counts = {"task": {"original": 10, "effective": 3}}
    with pytest.raises(ValueError, match="Expected 10 samples"):
        validate_sample_counts(counts, {"task"}, allow_partial=False)
    validate_sample_counts(counts, {"task"}, allow_partial=True, limit=3)
    with pytest.raises(ValueError, match="differ from resolved tasks"):
        validate_sample_counts(counts, {"task", "missing"}, allow_partial=True, limit=3)


def test_sample_counts_reject_offset_only_false_completeness():
    counts = {"task": {"original": 10, "effective": 10}}
    with pytest.raises(ValueError, match="Expected 7 samples"):
        validate_sample_counts(counts, {"task"}, allow_partial=True, offset=3)


def test_short_fractional_run_requires_rounded_split_size(tmp_path):
    counts = {"task": {"original": 10, "effective": 2}}
    with pytest.raises(ValueError, match="Expected 3 samples"):
        validate_sample_counts(counts, {"task"}, allow_partial=True, limit=0.21)
    counts["task"]["effective"] = 3
    log = tmp_path / "samples.jsonl"
    log.write_text('{"doc_id": 8}\n')
    args = dict(allow_partial=True, limit=0.21, offset=8, sample_files={"task": log})
    with pytest.raises(ValueError, match="Missing 1 requested"):
        validate_sample_counts(counts, {"task"}, **args)
    log.write_text('{"doc_id": 8}\n{"doc_id": 9}\n')
    assert validate_sample_counts(counts, {"task"}, **args) == {"task": {"original": 10, "effective": 2}}
    log.write_text('{"doc_id": 8}\n{"doc_id": 8}\n')
    with pytest.raises(ValueError, match="Duplicate or unexpected"):
        validate_sample_counts(counts, {"task"}, **args)


def test_publish_writes_stable_result_and_raw_artifact(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    results = output / "timestamp_results.json"
    results.write_text(
        json.dumps(
            {
                "results": {"erqa_leaf": {"erqa_acc,none": 0.4625}},
                "higher_is_better": {"erqa_leaf": {"erqa_acc": True}},
                "n-samples": {"erqa_leaf": {"original": 400, "effective": 400}},
                "group_subtasks": {"erqa": ["erqa_leaf"], "erqa_leaf": []},
                "config": {"resolved_cli_args": {"tasks": "erqa", "offset": 0}},
                "throughput": {"avg_speed": 12.0},
                "usage": {"total_tokens": 10},
                "git_hash": "abc",
                "git_branch": "branch",
                "lmms_eval_version": "1.2.3",
                "task_hashes": {"erqa": "hash"},
            }
        )
    )
    server_log = output / "server.log"
    lmms_log = output / "lmms.log"
    server_log.write_text("server")
    lmms_log.write_text("lmms")

    kwargs = dict(
        results_file=results,
        output_dir=output,
        backend="vllm",
        checkpoint=checkpoint,
        model_name="model",
        tasks="erqa",
        server_log=server_log,
        lmms_log=lmms_log,
    )
    with pytest.raises(ValueError, match="Resolved tasks differ from requested tasks"):
        publish(**(kwargs | {"tasks": "erqa,ocrbench"}))
    destination = publish(**kwargs)

    data = json.loads(destination.read_text())
    assert data["schema"] == SCHEMA
    assert data["status"] == "complete"
    assert data["partial"] is False
    assert data["limit"] is None
    assert data["offset"] == 0
    assert data["metrics"] == {"erqa_leaf/erqa_acc": 0.4625}
    assert data["sample_counts"]["erqa_leaf"]["effective"] == 400
    assert data["artifacts"] == ["raw/lmms_results.json", "server.log", "lmms.log"]
    assert json.loads((output / "raw/lmms_results.json").read_text())["git_hash"] == "abc"


def test_publish_rejects_nonfinite_nested_values_and_symlinked_raw_dir(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    server_log = output / "server.log"
    lmms_log = output / "lmms.log"
    server_log.touch()
    lmms_log.touch()
    payload = {
        "results": {"task": {"acc,none": 0.5}},
        "higher_is_better": {"task": {"acc": True}},
        "n-samples": {"task": {"original": 1, "effective": 1}},
        "group_subtasks": {"task": []},
        "config": {"resolved_cli_args": {"tasks": "task", "offset": 0}},
        "throughput": {"avg_speed": 1e400},
    }
    results = output / "results.json"
    results.write_text(json.dumps(payload).replace("Infinity", "1e400"))
    kwargs = {
        "results_file": results,
        "output_dir": output,
        "backend": "vllm",
        "checkpoint": checkpoint,
        "model_name": "model",
        "tasks": "task",
        "server_log": server_log,
        "lmms_log": lmms_log,
    }
    with pytest.raises(ValueError, match="non-finite JSON number"):
        publish(**kwargs)

    payload["throughput"]["avg_speed"] = 1.0
    results.write_text(json.dumps(payload))
    outside = tmp_path / "outside"
    outside.mkdir()
    (output / "raw").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="must not be a symlink"):
        publish(**kwargs)
    assert not (outside / "lmms_results.json").exists()
