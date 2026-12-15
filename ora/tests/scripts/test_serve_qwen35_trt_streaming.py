"""CPU tests for the Qwen3.5 TRT streaming server entry point."""

import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ora.data.norm_stats import EmbodimentNormStats
from scripts import serve_qwen35_trt_streaming as server
from scripts.serve_qwen35_trt_streaming import (
    _camera_contract,
    _resolve_action_start_offset_steps,
    _validate_startup_norm_stats,
)

pytestmark = pytest.mark.cpu


def test_cpu_threads_are_pinned_before_ora_imports():
    server_path = Path(__file__).resolve().parents[3] / "scripts" / "serve_qwen35_trt_streaming.py"
    module = ast.parse(server_path.read_text())

    torch_import_index = next(
        index
        for index, statement in enumerate(module.body)
        if isinstance(statement, ast.Import) and any(alias.name == "torch" for alias in statement.names)
    )
    thread_cap_index = next(
        index
        for index, statement in enumerate(module.body)
        if isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Attribute)
        and isinstance(statement.value.func.value, ast.Name)
        and statement.value.func.value.id == "torch"
        and statement.value.func.attr == "set_num_threads"
        and len(statement.value.args) == 1
        and isinstance(statement.value.args[0], ast.Constant)
        and statement.value.args[0].value == 1
        and not statement.value.keywords
    )
    ora_import_index = next(
        index
        for index, statement in enumerate(module.body)
        if isinstance(statement, ast.ImportFrom)
        and statement.module is not None
        and statement.module.startswith("ora")
    )

    assert torch_import_index < thread_cap_index < ora_import_index


def _serve_argv(*decode_args):
    return [
        "serve",
        "--engine-checkpoint",
        "/nonexistent",
        "--embodiment-id",
        "xdof_14dof_rel_eef_aa",
        "--camera",
        "base=320x512",
        *decode_args,
    ]


def test_camera_contract_preserves_order_and_builds_hwc_shapes():
    keys, shapes = _camera_contract(
        [
            "base=320x512",
            "left_wrist=200x320",
            "right_wrist=200x320",
        ]
    )

    assert keys == ("base", "left_wrist", "right_wrist")
    assert shapes == ((320, 512, 3), (200, 320, 3), (200, 320, 3))


@pytest.mark.parametrize(
    "values",
    [
        [],
        ["base"],
        ["base=0x512"],
        ["base=320x512", "base=200x320"],
    ],
)
def test_camera_contract_rejects_malformed_or_duplicate_entries(values):
    with pytest.raises(ValueError):
        _camera_contract(values)


def _norm_stats(action_dim=14, state_dim=20):
    return EmbodimentNormStats(
        action={"q01": [0.0] * action_dim, "q99": [1.0] * action_dim},
        state={"q01": [0.0] * state_dim, "q99": [1.0] * state_dim},
    )


def _norm_stats_validation_inputs(tokenizer_cls):
    tokenizer_cfg = SimpleNamespace(tokenizer_cls=tokenizer_cls)
    cfg = SimpleNamespace(
        action_norm_type="quantile",
        state_norm_type="quantile",
        action_tokenizer=tokenizer_cfg,
    )
    robot = SimpleNamespace(
        embodiment_id="xdof_14dof_rel_eef_aa",
        action=SimpleNamespace(dim=14, space="rel_eef_aa"),
        state=SimpleNamespace(dim=20),
    )
    return cfg, robot


def test_startup_norm_stats_match_robot_and_reach_tokenizer_contract():
    calls = []

    class RecordingTokenizer:
        def __init__(self, tokenizer_cfg):
            assert tokenizer_cfg.tokenizer_cls is RecordingTokenizer

        def validate_action_contract(self, **contract):
            calls.append(contract)

        def validate_norm_stats(self, stats, norm_type):
            calls.append((stats, norm_type))

    cfg, robot = _norm_stats_validation_inputs(RecordingTokenizer)
    norm_stats = _norm_stats()

    _validate_startup_norm_stats(cfg, robot, norm_stats)

    assert calls == [
        {
            "embodiment_id": "xdof_14dof_rel_eef_aa",
            "action_space": "rel_eef_aa",
        },
        (norm_stats.action, "quantile"),
    ]


@pytest.mark.parametrize(
    ("norm_stats", "match"),
    [
        (_norm_stats(state_dim=19), "state norm stats.*must be 20D"),
        (_norm_stats(action_dim=13), "action norm stats.*must be 14D"),
    ],
)
def test_startup_norm_stats_require_exact_robot_dimensions(norm_stats, match):
    class Tokenizer:
        def __init__(self, tokenizer_cfg):
            pass

        def validate_action_contract(self, **contract):
            pass

        def validate_norm_stats(self, stats, norm_type):
            pass

    cfg, robot = _norm_stats_validation_inputs(Tokenizer)

    with pytest.raises(ValueError, match=match):
        _validate_startup_norm_stats(cfg, robot, norm_stats)


def test_startup_norm_stats_propagate_tokenizer_rejection():
    class RejectingTokenizer:
        def __init__(self, tokenizer_cfg):
            pass

        def validate_action_contract(self, **contract):
            pass

        def validate_norm_stats(self, stats, norm_type):
            raise ValueError("runtime action rails do not match tokenizer artifact")

    cfg, robot = _norm_stats_validation_inputs(RejectingTokenizer)

    with pytest.raises(ValueError, match="rails do not match"):
        _validate_startup_norm_stats(cfg, robot, _norm_stats())


def test_main_validates_norm_stats_before_engine_construction(monkeypatch):
    import sys

    class StartupValidationReached(Exception):
        pass

    cfg = SimpleNamespace(
        eviction=True,
        emitted_action_horizon=5,
        trained_replan_stride=5,
        trained_action_start_offset_steps=0,
    )
    robot = SimpleNamespace(action=SimpleNamespace(dim=14), state=SimpleNamespace(dim=20))
    norm_stats = _norm_stats()

    monkeypatch.setattr(sys, "argv", _serve_argv())
    monkeypatch.setattr(server, "_load_engine_cfg", lambda checkpoint: (cfg, checkpoint / "native.json"))
    monkeypatch.setattr(server, "_validate_engine_action_contract", lambda checkpoint, loaded_cfg: None)
    monkeypatch.setattr(server, "get_robot_config", lambda embodiment_id: robot)
    monkeypatch.setattr(
        server,
        "NormStatsRegistry",
        SimpleNamespace(from_json=lambda path: SimpleNamespace(get=lambda embodiment_id: norm_stats)),
    )
    monkeypatch.setattr(
        server,
        "_validate_startup_norm_stats",
        lambda loaded_cfg, loaded_robot, loaded_stats: (_ for _ in ()).throw(StartupValidationReached),
    )
    monkeypatch.setattr(server, "_load_engine", lambda checkpoint: pytest.fail("engine loaded before validation"))

    with pytest.raises(StartupValidationReached):
        server.main()


def test_load_engine_cfg_uses_portable_sidecar_and_engine_root(tmp_path, monkeypatch):
    native_config = tmp_path / "one_model_config.json"
    native_config.write_text('{"class_path": "fake:Cfg", "pretrained": "source"}')
    digest = hashlib.sha256(native_config.read_bytes()).hexdigest()
    (tmp_path / "config.json").write_text(
        json.dumps({"one_model_native_config": {"path": native_config.name, "sha256": digest}})
    )
    seen = {}

    class FakeCfg:
        model_fields = {"pretrained": object()}

        @classmethod
        def resolve_checkpoint_artifacts(cls, checkpoint_dir, raw):
            seen["checkpoint_dir"] = checkpoint_dir
            return raw

        @classmethod
        def model_validate(cls, raw):
            seen["raw"] = raw
            return cls()

    monkeypatch.setattr(server, "Qwen3_5ActionModelCfg", FakeCfg)
    monkeypatch.setattr(server, "resolve_class", lambda class_path: FakeCfg)

    cfg, config_path = server._load_engine_cfg(tmp_path)

    assert isinstance(cfg, FakeCfg)
    assert config_path == native_config
    assert seen["checkpoint_dir"] == tmp_path
    assert seen["raw"]["pretrained"] is None


def test_load_engine_cfg_rejects_tampered_sidecar(tmp_path):
    native_config = tmp_path / "one_model_config.json"
    native_config.write_text("{}")
    (tmp_path / "config.json").write_text(
        json.dumps({"one_model_native_config": {"path": native_config.name, "sha256": "0" * 64}})
    )

    with pytest.raises(ValueError, match="does not match"):
        server._load_engine_cfg(tmp_path)


@pytest.mark.parametrize(
    "path",
    [
        "../outside.json",
        "/tmp/outside.json",
        "subdir/one_model_config.json",
    ],
)
def test_load_engine_cfg_rejects_nonportable_native_config_paths(tmp_path, path):
    (tmp_path / "config.json").write_text(json.dumps({"one_model_native_config": {"path": path, "sha256": "0" * 64}}))

    with pytest.raises(ValueError, match="must reference one_model_config.json"):
        server._load_engine_cfg(tmp_path)


def test_load_engine_cfg_rejects_symlinked_native_config(tmp_path):
    outside = tmp_path.parent / "outside-native-config.json"
    outside.write_text("{}")
    (tmp_path / "one_model_config.json").symlink_to(outside)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "one_model_native_config": {
                    "path": "one_model_config.json",
                    "sha256": hashlib.sha256(outside.read_bytes()).hexdigest(),
                }
            }
        )
    )

    with pytest.raises(ValueError, match="regular checkpoint file"):
        server._load_engine_cfg(tmp_path)


@pytest.mark.parametrize("tokenizer_family", ["rvq", "fsq"])
def test_engine_action_contract_validates_all_tokenizer_artifacts(tmp_path, tokenizer_family, monkeypatch):
    from ora.models.tokenizers import (
        BinningStateTokenizerCfg,
        FSQActionTokenizerCfg,
        RVQActionTokenizerCfg,
    )

    norm_stats = tmp_path / "norm_stats.json"
    norm_stats.write_text('{"robot": {}}\n')
    norm_metadata = {
        "path": norm_stats.name,
        "sha256": hashlib.sha256(norm_stats.read_bytes()).hexdigest(),
    }

    if tokenizer_family == "rvq":
        artifact = tmp_path / "action_codebook.safetensors"
        artifact.write_bytes(b"rvq codebook")
        action_tokenizer = RVQActionTokenizerCfg(
            codebook_path=str(artifact.resolve()),
            pose_dims=[0, 1, 2],
        )
        portable_tokenizer = action_tokenizer.model_copy(update={"codebook_path": artifact.name})
        artifact_metadata = {
            "action_codebook": {
                "path": artifact.name,
                "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            }
        }
        action_norm_type = "quantile"
    else:
        checkpoint = tmp_path / "action_tokenizer.pt"
        statistics = tmp_path / "action_tokenizer_stats.json"
        checkpoint.write_bytes(b"fsq checkpoint")
        statistics.write_text('{"q01": [], "q99": []}\n')
        action_tokenizer = FSQActionTokenizerCfg(
            checkpoint_path=str(checkpoint.resolve()),
            statistics_path=str(statistics.resolve()),
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            statistics_sha256=hashlib.sha256(statistics.read_bytes()).hexdigest(),
        )
        portable_tokenizer = action_tokenizer.model_copy(
            update={
                "checkpoint_path": checkpoint.name,
                "statistics_path": statistics.name,
            }
        )
        artifact_metadata = {
            "action_tokenizer_checkpoint": {
                "path": checkpoint.name,
                "sha256": action_tokenizer.checkpoint_sha256,
            },
            "action_tokenizer_statistics": {
                "path": statistics.name,
                "sha256": action_tokenizer.statistics_sha256,
            },
        }
        action_norm_type = "quantile_regularize"

    state_tokenizer = BinningStateTokenizerCfg()
    cfg = SimpleNamespace(
        action_protocol="direct_action_v1",
        action_tokenizer=action_tokenizer,
        state_tokenizer=state_tokenizer,
        trained_replan_stride=5,
        trained_action_start_offset_steps=0,
        emitted_action_horizon=5,
        max_action_steps=16,
        action_norm_type=action_norm_type,
        state_norm_type="quantile",
    )
    sidecar = {
        "action_protocol": cfg.action_protocol,
        "action_tokenizer": portable_tokenizer.model_dump(mode="json"),
        "state_tokenizer": state_tokenizer.model_dump(mode="json"),
        "token_layout": {"action_token_offset": 2, "action_token_count": 3},
        "trained_replan_stride": cfg.trained_replan_stride,
        "trained_action_start_offset_steps": cfg.trained_action_start_offset_steps,
        "emitted_action_horizon": cfg.emitted_action_horizon,
        "max_action_steps": cfg.max_action_steps,
        "action_norm_type": cfg.action_norm_type,
        "state_norm_type": cfg.state_norm_type,
        "norm_stats": norm_metadata,
        "action_codebook": None,
        **artifact_metadata,
    }
    (tmp_path / "action_config.json").write_text(json.dumps(sidecar))
    (tmp_path / "config.json").write_text(
        json.dumps({"one_model_action_config": {"path": "action_config.json", "schema_version": 4}})
    )
    monkeypatch.setattr(server, "action_vocab_layout", lambda _cfg: (2, 3))

    server._validate_engine_action_contract(tmp_path, cfg)

    artifact_path = tmp_path / next(iter(artifact_metadata.values()))["path"]
    artifact_path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256|does not match"):
        server._validate_engine_action_contract(tmp_path, cfg)


def test_engine_action_contract_treats_missing_offset_as_legacy_zero(tmp_path, monkeypatch):
    cfg = SimpleNamespace(
        action_protocol="direct_action_v1",
        action_tokenizer=SimpleNamespace(
            model_dump=lambda **_kwargs: {"class_path": "fake:Tokenizer"},
        ),
        state_tokenizer=SimpleNamespace(model_dump=lambda **_kwargs: {"class_path": "fake:StateTokenizer"}),
        trained_replan_stride=5,
        trained_action_start_offset_steps=0,
        emitted_action_horizon=5,
        max_action_steps=16,
        action_norm_type="quantile",
        state_norm_type="quantile",
    )
    norm_stats = tmp_path / "norm_stats.json"
    norm_stats.write_text("{}")
    sidecar = {
        "action_protocol": cfg.action_protocol,
        "action_tokenizer": {"class_path": "fake:Tokenizer"},
        "state_tokenizer": {"class_path": "fake:StateTokenizer"},
        "token_layout": {"action_token_offset": 2, "action_token_count": 3},
        "trained_replan_stride": 5,
        "emitted_action_horizon": 5,
        "max_action_steps": 16,
        "action_norm_type": "quantile",
        "state_norm_type": "quantile",
        "norm_stats": {
            "path": "norm_stats.json",
            "sha256": hashlib.sha256(norm_stats.read_bytes()).hexdigest(),
        },
    }
    (tmp_path / "action_config.json").write_text(json.dumps(sidecar))
    (tmp_path / "config.json").write_text(
        json.dumps({"one_model_action_config": {"path": "action_config.json", "schema_version": 4}})
    )
    monkeypatch.setattr(
        server,
        "_resolved_action_tokenizer_config",
        lambda _checkpoint, serialized: (serialized, set()),
    )
    monkeypatch.setattr(server, "action_vocab_layout", lambda _cfg: (2, 3))

    server._validate_engine_action_contract(tmp_path, cfg)


def _write_native_config_sidecar(cfg, directory, hf_config):
    """Write the portable native-config fixture accompanying an HF engine export."""
    path = directory / "one_model_config.json"
    payload = cfg.model_dump(mode="json", serialize_as_any=True)
    payload["arch_source"] = "."
    path.write_text(json.dumps(payload))
    hf_config["one_model_native_config"] = {
        "path": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _engine_checkpoint_with_controls(tmp_path, controls, num_actions=3):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from ora.models.qwen3_vl_action.action_content import register_action_tokens, register_control_tokens
    from ora.models.tokenizers import FASTActionTokenizerCfg

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"x": 0, "<|im_end|>": 1})),
        eos_token="<|im_end|>",
    )
    register_action_tokens(tokenizer, num_actions)
    register_control_tokens(tokenizer, controls, num_action_tokens=num_actions)
    tokenizer.save_pretrained(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    cfg = server.Qwen3_5ActionModelCfg(
        action_protocol="direct_action_v1",
        arch_source=str(tmp_path.resolve()),
        action_tokenizer=FASTActionTokenizerCfg(num_tokens=num_actions),
        control_tokens=controls,
    )
    norm_stats = tmp_path / "norm_stats.json"
    norm_stats.write_text("{}")
    hf_config = {
        "text_config": {"vocab_size": len(tokenizer)},
        "one_model_action_config": {"path": "action_config.json", "schema_version": 6},
    }
    sidecar = {
        "schema": "one_model.qwen3_5_action",
        "schema_version": 6,
        "action_protocol": "direct_action_v1",
        "action_tokenizer": cfg.action_tokenizer.model_dump(mode="json"),
        "state_tokenizer": cfg.state_tokenizer.model_dump(mode="json"),
        "token_layout": {
            "action_token_offset": 2,
            "action_token_count": num_actions,
            "control_token_offset": 2 + num_actions,
            "control_tokens": list(controls),
        },
        "trained_replan_stride": None,
        "trained_action_start_offset_steps": 0,
        "emitted_action_horizon": None,
        "max_action_steps": 16,
        "action_norm_type": "quantile",
        "state_norm_type": "quantile",
        "norm_stats": {"path": norm_stats.name, "sha256": hashlib.sha256(norm_stats.read_bytes()).hexdigest()},
    }
    (tmp_path / "action_config.json").write_text(json.dumps(sidecar))
    _write_native_config_sidecar(cfg, tmp_path, hf_config)
    (tmp_path / "config.json").write_text(json.dumps(hf_config))
    loaded, _ = server._load_engine_cfg(tmp_path)
    return loaded


def test_engine_loads_class_tags_from_before_package_rename(tmp_path):
    _engine_checkpoint_with_controls(tmp_path, ())
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    for key in ("one_model_native_config", "one_model_action_config"):
        file = tmp_path / config[key]["path"]
        file.write_text(file.read_text().replace('"ora.models.', '"one_model.models.'))
        config[key]["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    config_path.write_text(json.dumps(config))

    loaded, _ = server._load_engine_cfg(tmp_path)
    assert type(loaded).__module__.startswith("ora.")
    server._validate_engine_action_contract(tmp_path, loaded)


@pytest.mark.parametrize("num_actions", [0, 3])
@pytest.mark.parametrize("controls", [(), ("<|robot_task_done|>",), ("<|robot_task_done|>", "<|robot_abort|>")])
def test_engine_action_contract_accepts_exported_ordered_controls(tmp_path, controls, num_actions):
    cfg = _engine_checkpoint_with_controls(tmp_path, controls, num_actions)

    server._validate_engine_action_contract(tmp_path, cfg)


@pytest.mark.parametrize(
    "corruption",
    ["empty", "missing", "reordered", "offset", "missing_offset", "tokenizer_missing", "tokenizer_reordered"],
)
def test_engine_action_contract_rejects_control_layout_mismatch(tmp_path, corruption):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from ora.models.qwen3_vl_action.action_content import register_action_tokens, register_control_tokens

    controls = ("<|robot_task_done|>", "<|robot_abort|>")
    cfg = _engine_checkpoint_with_controls(tmp_path, controls)
    sidecar_path = tmp_path / "action_config.json"
    sidecar = json.loads(sidecar_path.read_text())
    layout = sidecar["token_layout"]
    if corruption == "empty":
        layout["control_tokens"] = []
    elif corruption == "missing":
        del layout["control_tokens"]
    elif corruption == "reordered":
        layout["control_tokens"].reverse()
    elif corruption == "offset":
        layout["control_token_offset"] += 1
    elif corruption == "missing_offset":
        del layout["control_token_offset"]
    else:
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel({"x": 0, "<|im_end|>": 1})),
            eos_token="<|im_end|>",
        )
        register_action_tokens(tokenizer, 3)
        if corruption == "tokenizer_reordered":
            register_control_tokens(tokenizer, tuple(reversed(controls)), num_action_tokens=3)
        tokenizer.save_pretrained(tmp_path)
    sidecar_path.write_text(json.dumps(sidecar))

    with pytest.raises(ValueError, match="does not match|contiguous control"):
        server._validate_engine_action_contract(tmp_path, cfg)


@pytest.mark.parametrize("explicit_empty_controls", [False, True])
def test_engine_action_contract_defaults_legacy_controls_to_empty(tmp_path, explicit_empty_controls):
    cfg = _engine_checkpoint_with_controls(tmp_path, ())
    config_path = tmp_path / "config.json"
    hf_config = json.loads(config_path.read_text())
    hf_config["one_model_action_config"]["schema_version"] = 4
    sidecar_path = tmp_path / "action_config.json"
    sidecar = json.loads(sidecar_path.read_text())
    sidecar["schema_version"] = 4
    del sidecar["token_layout"]["control_token_offset"]
    if not explicit_empty_controls:
        del sidecar["token_layout"]["control_tokens"]
    sidecar_path.write_text(json.dumps(sidecar))
    native_path = tmp_path / "one_model_config.json"
    native = json.loads(native_path.read_text())
    del native["control_tokens"]
    native_path.write_text(json.dumps(native))
    hf_config["one_model_native_config"]["sha256"] = hashlib.sha256(native_path.read_bytes()).hexdigest()
    config_path.write_text(json.dumps(hf_config))
    cfg, _ = server._load_engine_cfg(tmp_path)
    assert cfg.control_tokens == ()

    server._validate_engine_action_contract(tmp_path, cfg)


@pytest.mark.parametrize(
    ("checkpoint_offset", "runtime_offset", "allow_untrained_offset", "expected"),
    [
        (0, None, False, 0),
        (0, 3, True, 3),
        (3, None, False, 3),
        (3, 3, False, 3),
    ],
)
def test_resolve_action_start_offset_steps(
    checkpoint_offset,
    runtime_offset,
    allow_untrained_offset,
    expected,
):
    cfg = SimpleNamespace(
        emitted_action_horizon=5,
        trained_action_start_offset_steps=checkpoint_offset,
    )

    assert (
        _resolve_action_start_offset_steps(
            cfg,
            runtime_offset,
            allow_untrained_offset=allow_untrained_offset,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("checkpoint_offset", "runtime_offset", "match"),
    [
        (0, -1, r"\[0, 5\]"),
        (0, 6, r"\[0, 5\]"),
        (0, 3, "allow-untrained"),
        (3, 2, "does not match"),
    ],
)
def test_resolve_action_start_offset_steps_rejects_invalid_values(checkpoint_offset, runtime_offset, match):
    cfg = SimpleNamespace(
        emitted_action_horizon=5,
        trained_action_start_offset_steps=checkpoint_offset,
    )

    with pytest.raises(ValueError, match=match):
        _resolve_action_start_offset_steps(cfg, runtime_offset)


def test_action_cfg_resolves_portable_arch_source_to_checkpoint(tmp_path):
    raw = server.Qwen3_5ActionModelCfg.resolve_checkpoint_artifacts(tmp_path, {"arch_source": "."})

    assert raw["arch_source"] == str(tmp_path.resolve())


@pytest.mark.parametrize(
    ("decode_args", "match"),
    [
        (("--temperature", "-0.1"), "action_temperature"),
        (("--text-temperature", "nan"), "text_temperature"),
        (("--action-temperature", "inf"), "action_temperature"),
        (("--top-k", "-1"), "text_top_k"),
        (("--text-top-k", "-1"), "text_top_k"),
        (("--action-top-k", "-1"), "action_top_k"),
        (
            ("--adaptive-action-temperature", "--action-temperature", "1.1"),
            r"action_temperature must be in \[0, 1\]",
        ),
        (
            ("--adaptive-action-temperature", "--temperature", "-0.1"),
            r"action_temperature must be in \[0, 1\]",
        ),
        (
            ("--adaptive-action-temperature", "--temperature", "1.1"),
            r"action_temperature must be in \[0, 1\]",
        ),
        (
            ("--adaptive-action-temperature", "--action-temperature", "nan"),
            r"action_temperature must be in \[0, 1\]",
        ),
        (
            ("--temperature", "0.3", "--text-temperature", "0.2"),
            "legacy temperature",
        ),
        (
            ("--temperature", "0.3", "--text-temperature", "0"),
            "legacy temperature",
        ),
        (
            ("--top-k", "25", "--action-top-k", "10"),
            "legacy top_k",
        ),
        (
            ("--top-k", "25", "--action-top-k", "0"),
            "legacy top_k",
        ),
    ],
)
def test_invalid_decode_options_are_rejected_before_loading_checkpoint(monkeypatch, decode_args, match):
    import sys

    from scripts.serve_qwen35_trt_streaming import main

    monkeypatch.setattr(sys, "argv", _serve_argv(*decode_args))
    with pytest.raises(ValueError, match=match):
        main()


@pytest.mark.parametrize(
    ("decode_args", "expected"),
    [
        ((), (0.0, 10, 0.05, 25)),
        (("--temperature", "0", "--top-k", "0"), (0.0, 0, 0.0, 0)),
        (
            (
                "--text-temperature",
                "0.2",
                "--text-top-k",
                "11",
                "--action-temperature",
                "0.6",
                "--action-top-k",
                "23",
            ),
            (0.2, 11, 0.6, 23),
        ),
        (
            ("--temperature", "0.3", "--top-k", "25"),
            (0.3, 25, 0.3, 25),
        ),
    ],
)
def test_decode_cli_options_forward_and_resolve_legacy_aliases(monkeypatch, decode_args, expected):
    import sys

    class ConfigCaptured(Exception):
        pass

    real_config_cls = server.Qwen35TrtBackendCfg
    captured = {}

    def capture_config(**kwargs):
        captured["config"] = real_config_cls(**kwargs)
        raise ConfigCaptured

    monkeypatch.setattr(sys, "argv", _serve_argv(*decode_args))
    monkeypatch.setattr(server, "Qwen35TrtBackendCfg", capture_config)

    with pytest.raises(ConfigCaptured):
        server.main()

    config = captured["config"]
    assert (
        config.text_temperature,
        config.text_top_k,
        config.action_temperature,
        config.action_top_k,
    ) == expected


@pytest.mark.parametrize(
    ("decode_args", "message"),
    [
        (("--mtp",), "action_temperature=0"),
        (("--mtp", "--temperature", "0"), "adaptive_action_temperature=False"),
        (
            ("--mtp", "--temperature", "0", "--no-adaptive-action-temperature", "--gripper-diagnostics-path", "x"),
            "gripper diagnostics",
        ),
    ],
)
def test_mtp_cli_rejects_unsupported_options_before_checkpoint_loading(monkeypatch, decode_args, message):
    import sys

    monkeypatch.setattr(sys, "argv", _serve_argv(*decode_args))
    with pytest.raises(ValueError, match=message):
        server.main()


def test_mtp_cli_enables_greedy_backend_configuration(monkeypatch):
    import sys

    class ConfigCaptured(Exception):
        pass

    real_config_cls = server.Qwen35TrtBackendCfg
    captured = {}

    def capture_config(**kwargs):
        captured["config"] = real_config_cls(**kwargs)
        raise ConfigCaptured

    monkeypatch.setattr(
        sys,
        "argv",
        _serve_argv("--mtp", "--temperature", "0", "--no-adaptive-action-temperature"),
    )
    monkeypatch.setattr(server, "Qwen35TrtBackendCfg", capture_config)
    with pytest.raises(ConfigCaptured):
        server.main()
    assert captured["config"].mtp
    assert captured["config"].text_temperature == captured["config"].action_temperature == 0
    assert not captured["config"].adaptive_action_temperature


@pytest.mark.parametrize("defect", ["partial_head", "missing_head", "missing_metadata"])
def test_engine_rejects_inconsistent_mtp_headers_before_trt_registration(tmp_path, monkeypatch, defect):
    import torch
    from safetensors.torch import save_file

    from ora.inference.trtllm.mtp_artifacts import MTP_METADATA

    config = {
        "one_model_mtp": dict(MTP_METADATA),
        "text_config": {
            "model_type": "qwen3_5_text",
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False,
            "attention_bias": False,
            "hidden_size": 4,
            "intermediate_size": 8,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 4,
        },
    }
    state = {"mtp.fc.weight": torch.ones(4, 8, dtype=torch.bfloat16)}
    if defect == "missing_head":
        state = {"backbone.weight": torch.ones(1, dtype=torch.bfloat16)}
    elif defect == "missing_metadata":
        config.pop("one_model_mtp")
    (tmp_path / "config.json").write_text(json.dumps(config))
    save_file(state, tmp_path / "model.safetensors")
    monkeypatch.setattr(
        server,
        "Qwen35EvictionRuntime",
        lambda: pytest.fail("TensorRT registration began before checkpoint header validation"),
    )
    with pytest.raises(ValueError, match="MTP checkpoint key mismatch|without retained-head metadata"):
        server._load_engine(tmp_path, max_seq_len=128)


def test_engine_header_validation_allows_legacy_headless_checkpoint(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file

    class RegistrationReached(Exception):
        pass

    def register():
        raise RegistrationReached

    (tmp_path / "config.json").write_text("{}")
    save_file({"backbone.weight": torch.ones(1, dtype=torch.bfloat16)}, tmp_path / "model.safetensors")
    monkeypatch.setattr(server, "Qwen35EvictionRuntime", register)
    with pytest.raises(RegistrationReached):
        server._load_engine(tmp_path, max_seq_len=128)


def test_fp8_mtp_rejects_before_runtime_registration_or_engine_loading(tmp_path, monkeypatch):
    from ora.inference.trtllm.mtp_artifacts import MTP_METADATA

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "dtype": "bfloat16",
                "text_config": {"dtype": "bfloat16"},
                "one_model_mtp": MTP_METADATA,
                "quantization_config": {
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {"layer": {"quant_algo": "FP8"}},
                },
            }
        )
    )
    monkeypatch.setattr(server, "Qwen35EvictionRuntime", lambda: pytest.fail("TRT registration began"))
    with pytest.raises(ValueError, match="unquantized BF16 target"):
        server._load_engine(tmp_path, max_seq_len=128, mtp=True)


def test_runtime_fp8_row_mtp_rejects_before_checkpoint_or_hardware_access(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(server.torch.cuda, "is_available", lambda: pytest.fail("hardware accessed"))
    monkeypatch.setattr(server, "validate_mtp_checkpoint", lambda *args, **kwargs: pytest.fail("checkpoint accessed"))
    with pytest.raises(ValueError, match="MTP.*fp8-row"):
        server._load_engine(tmp_path, max_seq_len=128, mtp=True, decoder_weights="fp8-row")
    monkeypatch.setattr(sys, "argv", _serve_argv("--mtp", "--decoder-weights", "fp8-row"))
    with pytest.raises(ValueError, match="MTP.*fp8-row"):
        server.main()


@pytest.mark.parametrize(
    ("flags", "sm90", "enabled", "fp8"),
    [
        ({}, True, True, False),
        ({"single_row_gemm": False}, True, False, False),
        ({}, False, False, False),
        ({"decoder_weights": "fp8-row"}, True, True, True),
        ({"decoder_weights": "fp8"}, True, True, True),
    ],
)
def test_engine_loader_installs_and_reports_production_projection_policy(
    monkeypatch, tmp_path, flags, sm90, enabled, fp8
):
    import sys

    events = []
    decoder, lm_head, projector = object(), object(), object()
    engine = SimpleNamespace(model=SimpleNamespace(llm=SimpleNamespace(model=decoder, lm_head=lm_head)))

    def install_linears(module):
        assert module is decoder
        events.append("linears")
        return 14

    def install_fusions(module):
        assert module is decoder
        events.append("fusions")
        return 2, 3

    def install_fp8(module, *, all_rows):
        assert module is decoder
        assert all_rows == (flags["decoder_weights"] == "fp8")
        events.append("fp8")
        return 12

    def install_projector(module, value):
        assert module is lm_head and value is projector
        events.append("lm_head")

    def build_engine(**kwargs):
        assert kwargs["llm_args"].enable_autotuner is False
        events.append("load")
        return engine

    monkeypatch.setattr(server.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(server.torch.cuda, "get_device_capability", lambda: (9, 0) if sm90 else (8, 9))
    monkeypatch.setattr(server, "validate_mtp_checkpoint", lambda *args, **kwargs: None)
    monkeypatch.setattr(server, "Qwen35EvictionRuntime", lambda: None)
    monkeypatch.setattr(
        server, "DenseSharedLMHeadProjector", lambda *, single_row_gemm: projector if single_row_gemm else None
    )
    monkeypatch.setattr(server, "install_shared_lm_head_projector", install_projector)
    modules = {
        "tensorrt_llm._torch.pyexecutor.model_engine": SimpleNamespace(PyTorchModelEngine=build_engine),
        "tensorrt_llm.llmapi.llm_args": SimpleNamespace(TorchLlmArgs=lambda **kwargs: SimpleNamespace(**kwargs)),
        "tensorrt_llm.mapping": SimpleNamespace(Mapping=lambda **kwargs: SimpleNamespace(**kwargs)),
        "ora.inference.trtllm.single_row_gemm": SimpleNamespace(
            install_single_row_gemm=install_linears,
            install_single_row_fusions=install_fusions,
            install_single_row_fp8_weights=install_fp8,
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    assert server._load_engine(tmp_path, max_seq_len=128, mtp=not fp8, **flags) is engine
    assert events == (["load", "linears", "fusions", *(["fp8"] if fp8 else []), "lm_head"] if enabled else ["load"])
    policy = engine.one_model_optimization_policy
    assert policy["single_row_gemm_requested"] is flags.get("single_row_gemm", True)
    assert policy["single_row_gemm_enabled"] is policy["small_m_gemm_enabled"] is enabled
    assert policy["decoder_linears"] == (14 if enabled else 0)
    assert policy["gdn_input_fusions"] == (2 if enabled else 0)
    assert policy["gated_mlp_fusions"] == (3 if enabled else 0)
    assert policy["fp8_weight_copies"] == (12 if fp8 else 0)
    assert policy["runtime_decoder_weights"] == flags.get("decoder_weights", "bf16")
    assert policy["shared_lm_head_projector"] == ("single_row_bf16" if enabled else "default")
    json.dumps(policy, allow_nan=False)


@pytest.mark.parametrize(
    ("decode_args", "prevent", "adaptive"),
    [
        ((), True, True),
        (("--no-adaptive-action-temperature",), True, False),
        (("--no-prevent-repeated-action-turns",), False, True),
        (("--no-prevent-repeated-action-turns", "--no-adaptive-action-temperature"), False, False),
        (("--prevent-repeated-action-turns", "--adaptive-action-temperature"), True, True),
    ],
)
def test_action_repeat_flags_forward_independently_to_backend_config(monkeypatch, decode_args, prevent, adaptive):
    import sys

    class ConfigCaptured(Exception):
        pass

    real_config_cls = server.Qwen35TrtBackendCfg
    captured = {}

    def capture_config(**kwargs):
        captured["config"] = real_config_cls(**kwargs)
        raise ConfigCaptured

    monkeypatch.setattr(sys, "argv", _serve_argv(*decode_args))
    monkeypatch.setattr(server, "Qwen35TrtBackendCfg", capture_config)

    with pytest.raises(ConfigCaptured):
        server.main()

    assert captured["config"].prevent_repeated_action_turns is prevent
    assert captured["config"].adaptive_action_temperature is adaptive


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_action_decoder_device_forwards_to_backend_config(monkeypatch, device):
    import sys

    class ConfigCaptured(Exception):
        pass

    real_config_cls = server.Qwen35TrtBackendCfg
    captured = {}

    def capture_config(**kwargs):
        captured["config"] = real_config_cls(**kwargs)
        raise ConfigCaptured

    monkeypatch.setattr(sys, "argv", _serve_argv("--action-decoder-device", device))
    monkeypatch.setattr(server, "Qwen35TrtBackendCfg", capture_config)

    with pytest.raises(ConfigCaptured):
        server.main()

    assert captured["config"].action_decoder_device == device


@pytest.mark.parametrize(
    ("flags", "sm90"), [(("--no-single-row-gemm",), True), ((), False)], ids=["kernels-disabled", "not-sm90"]
)
def test_fp8_row_decode_is_rejected_where_it_would_silently_run_bf16(monkeypatch, flags, sm90):
    import sys

    monkeypatch.setattr(sys, "argv", _serve_argv("--decoder-weights", "fp8-row", *flags))
    monkeypatch.setattr(server.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(server.torch.cuda, "get_device_capability", lambda *args: (9, 0) if sm90 else (8, 9))
    monkeypatch.setattr(server, "_load_engine_cfg", lambda path: pytest.fail("validation must precede loading"))
    with pytest.raises(ValueError, match="fp8-row needs the single-row decoder kernels"):
        server.main()


@pytest.mark.parametrize("capacity", [None, 4096])
@pytest.mark.parametrize("mtp", [False, True])
def test_context_capacity_reaches_engine_graphs_and_server_hello(monkeypatch, capacity, mtp):
    import sys

    monkeypatch.setattr(server.torch.cuda, "is_available", lambda: False)
    expected = 16384 if capacity is None else capacity
    extra = () if capacity is None else ("--max-context-tokens", str(capacity), "--text-graph-capacity", str(capacity))
    if mtp:
        extra += ("--mtp", "--action-temperature", "0", "--no-adaptive-action-temperature")
    monkeypatch.setattr(sys, "argv", _serve_argv(*extra))
    cfg = SimpleNamespace(
        eviction=True,
        emitted_action_horizon=5,
        trained_replan_stride=5,
        trained_action_start_offset_steps=0,
        adapter_cls=lambda cfg: object(),
    )
    robot = SimpleNamespace(action=SimpleNamespace(dim=20), state=SimpleNamespace(dim=20))
    captured = {}
    monkeypatch.setattr(server, "_load_engine_cfg", lambda path: (cfg, path / "native.json"))
    monkeypatch.setattr(server, "_validate_engine_action_contract", lambda *args: None)
    monkeypatch.setattr(server, "_validate_startup_norm_stats", lambda *args: None)
    monkeypatch.setattr(
        server,
        "validate_mtp_checkpoint",
        lambda _checkpoint, *, require_execution: captured.update(mtp=require_execution),
    )
    monkeypatch.setattr(server, "_sha256", lambda path: "0" * 64)
    monkeypatch.setattr(server, "get_robot_config", lambda name: robot)
    monkeypatch.setattr(
        server, "NormStatsRegistry", SimpleNamespace(from_json=lambda path: SimpleNamespace(get=lambda name: object()))
    )
    monkeypatch.setattr(server, "Qwen35EvictionRuntime", lambda: None)

    def engine(**kwargs):
        captured["engine_capacity"] = kwargs["llm_args"].max_seq_len
        return SimpleNamespace(model=object())

    monkeypatch.setitem(
        sys.modules, "tensorrt_llm._torch.pyexecutor.model_engine", SimpleNamespace(PyTorchModelEngine=engine)
    )
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm.llmapi.llm_args",
        SimpleNamespace(TorchLlmArgs=lambda **kwargs: SimpleNamespace(**kwargs)),
    )
    monkeypatch.setitem(
        sys.modules, "tensorrt_llm.mapping", SimpleNamespace(Mapping=lambda **kwargs: SimpleNamespace(**kwargs))
    )

    def backend(*args, config, **kwargs):
        captured["graph_capacity"] = config.text_graph_capacity
        return object()

    class Server:
        def __init__(self, backend, config, **_hooks):  # image_tokens / warm_cameras: the image-token limit's hooks
            captured["hello_capacity"] = config.max_context_tokens
            captured["host"] = config.host

        async def run(self):
            captured["order"].append("listen")

    async def warm_up(backend, *, turns, **kwargs):
        captured["order"].append(f"warmup:{turns}")

    captured["order"] = []
    monkeypatch.setattr(server, "Qwen35TrtStreamingBackend", backend)
    monkeypatch.setattr(server, "StreamingInferenceServer", Server)
    monkeypatch.setattr(server, "warm_up_backend", warm_up)
    server.main()
    assert captured == {
        "engine_capacity": expected,
        "graph_capacity": expected,
        "hello_capacity": expected,
        "host": "127.0.0.1",
        "order": ["warmup:6", "listen"],  # clients connect only to a warmed server
        "mtp": mtp,
    }


def test_mismatched_context_capacities_reject_before_engine_load(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", _serve_argv("--max-context-tokens", "4096"))
    cfg = SimpleNamespace(
        eviction=True,
        emitted_action_horizon=5,
        trained_replan_stride=5,
        trained_action_start_offset_steps=0,
    )
    monkeypatch.setattr(server, "_load_engine_cfg", lambda path: (cfg, path / "native.json"))
    monkeypatch.setattr(
        server, "_load_engine", lambda *args, **kwargs: pytest.fail("engine loaded for mismatched limits")
    )
    with pytest.raises(ValueError, match="must equal text-graph-capacity"):
        server.main()


def test_real_action_cfg_accepts_portable_and_local_arch_source(tmp_path):
    cfg = server.Qwen3_5ActionModelCfg(action_protocol="direct_action_v1")
    (tmp_path / "action_config.json").write_text(
        json.dumps({"action_tokenizer": cfg.action_tokenizer.model_dump(mode="json")})
    )
    hf_config = {"one_model_action_config": {"path": "action_config.json", "schema_version": 4}}
    _write_native_config_sidecar(cfg, tmp_path, hf_config)
    (tmp_path / "config.json").write_text(json.dumps(hf_config))
    loaded, _ = server._load_engine_cfg(tmp_path)
    assert loaded.arch_source == str(tmp_path.resolve())
    with pytest.raises(ValueError):
        server.Qwen3_5ActionModelCfg(action_protocol="direct_action_v1", arch_source="Qwen/typo")
