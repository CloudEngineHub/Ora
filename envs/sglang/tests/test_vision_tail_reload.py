"""CPU checks of the actual updater's vision-cache transaction boundary."""

from __future__ import annotations

import inspect
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch
from sglang.srt import runtime_context
from sglang.srt.managers import scheduler
from sglang.srt.managers.io_struct import (
    BeginWeightUpdateReqInput,
    ContinueGenerationReqInput,
    EndWeightUpdateReqInput,
)
from sglang.srt.managers.scheduler_components import weight_updater as scheduler_updater
from sglang.srt.model_executor import one_model_vision_tail as vision
from sglang.srt.model_executor.model_runner_components import weight_updater as updater
from sglang.srt.server_args import ServerArgs


@pytest.fixture
def transaction(monkeypatch):
    events = []
    model = torch.nn.Linear(1, 1, bias=False)
    model.requires_grad_(False)
    model.device = torch.device("cpu")
    owner = vision.VisionTailOwner(model, ServerArgs(model_path="cpu-contract-no-model"))
    cache = vision.ExactTailCache(lambda: None, model, object)
    owner.cache = cache
    prior_output = torch.tensor([3.0])
    config = NS(model_path="old", dtype=torch.float32)
    state = NS(selected=True, fail=False, calls=0, events=events, owner=owner, cache=cache, model=model)
    monkeypatch.setattr(updater, "get_model", lambda: NS(weight_cache_mode="off"))
    monkeypatch.setattr(updater, "get_mm", lambda: NS(one_model_vision_tail_graph=state.selected))
    monkeypatch.setattr(updater, "vision_tail_owner", lambda model: owner)
    monkeypatch.setattr(updater, "_unsupported_derived_weight_cache_error", lambda model: None)
    monkeypatch.setattr(updater, "get_available_gpu_memory", lambda *args, **kwargs: 0)
    monkeypatch.setattr(updater, "get_pp_stage_load_group", lambda: None)

    class Loader:
        Source = NS(init_new=lambda *args: None)

        def _get_weights_iterator(self, source):
            events.append("iterator")
            return iter([("weight", torch.ones(1, 1))])

        @staticmethod
        def restore_weights_before_loading(model, device):
            assert owner.updating is state.selected
            events.append("restore")

        def load_weights_and_postprocess(self, model, weights, device):
            assert owner.updating is state.selected
            state.calls += 1
            events.append("write")
            # This loader write changes values without changing pointer or version.
            model.weight.data.copy_(next(weights)[1])
            if state.fail and state.calls == 1:
                raise RuntimeError("postprocess failed")
            events.append("postprocess")

    monkeypatch.setattr(updater, "DefaultModelLoader", Loader)
    monkeypatch.setattr(updater, "get_model_loader", lambda *args: Loader())

    def synchronize(device):
        assert owner.updating
        events.append("synchronize")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)

    def update_fields(*args, **kwargs):
        assert not owner.updating
        assert owner.cache is None if state.selected else owner.cache is cache
        events.append("fields")

    state.runner = updater.WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=config,
        custom_weight_loaders={},
        get_model=lambda: model,
        update_model_fields=update_fields,
        recapture_cuda_graph=lambda: pytest.fail("CPU reload must not capture decode graphs"),
        get_model_runner=lambda: None,
    )
    state.prior_output = prior_output
    return state


def test_disk_success_retires_even_unchanged_storage_and_version_before_ack(transaction):
    state = transaction
    pointer, version = state.model.weight.data_ptr(), state.model.weight._version
    success, _ = state.runner.update_weights_from_disk("new", "auto")
    assert success
    assert state.model.weight.data_ptr() == pointer and state.model.weight._version == version
    assert state.events == ["iterator", "restore", "write", "postprocess", "synchronize", "fields"]
    assert state.owner.generation == 1 and state.owner.cache is None and not state.owner.updating
    assert state.cache.retired and not state.cache.entries and state.cache.retained_tensor_bytes == 0
    with pytest.raises(vision.UnsupportedCapture, match="retired"):
        state.cache.run(None)
    assert torch.equal(state.prior_output, torch.tensor([3.0]))
    assert not torch.cuda.is_initialized()


def test_failed_disk_write_and_rollback_never_reenable_old_cache(transaction):
    state = transaction
    state.fail = True
    success, message = state.runner.update_weights_from_disk("new", "auto")
    assert not success and "postprocess failed" in message
    assert state.owner.updating and state.owner.generation == 0
    assert "fields" not in state.events and "synchronize" not in state.events
    with pytest.raises(vision.UnsupportedCapture, match="retired"):
        state.cache.run(None)
    with pytest.raises(vision.UnsupportedCapture, match="updating"):
        state.owner.require_ready()
    with pytest.raises(vision.UnsupportedCapture, match="updating"):
        state.owner.run(None, None, None, None, None, None)
    with pytest.raises(vision.UnsupportedCapture, match="updating"):
        state.owner.begin_weight_update()


def test_disabled_disk_update_preserves_existing_path(transaction, monkeypatch):
    state = transaction
    state.selected = False
    monkeypatch.setattr(updater, "vision_tail_owner", lambda model: pytest.fail("Disabled update looked up a cache"))
    success, _ = state.runner.update_weights_from_disk("new", "auto")
    assert success and state.owner.generation == 0 and not state.cache.retired
    assert state.events == ["iterator", "restore", "write", "postprocess", "fields"]


def test_completion_sync_failure_keeps_old_references_retired_and_owner_blocked(transaction, monkeypatch):
    state = transaction

    def fail(device):
        raise RuntimeError("synchronization failed")

    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    with pytest.raises(RuntimeError, match="synchronization failed"):
        state.runner.update_weights_from_disk("new", "auto")
    assert state.owner.updating and state.owner.cache is state.cache
    assert state.cache.retired and state.owner.generation == 0 and "fields" not in state.events
    with pytest.raises(vision.UnsupportedCapture, match="retired"):
        state.cache.run(None)


def test_disabled_tensor_update_keeps_native_loading_available(transaction, monkeypatch):
    state = transaction
    state.selected = False
    monkeypatch.setattr(runtime_context, "get_mm", lambda: NS(one_model_vision_tail_graph=False))
    monkeypatch.setattr(updater, "get_parallel", lambda: NS(tp_rank=0))
    monkeypatch.setattr(updater, "monkey_patch_torch_reductions", lambda: None)
    success, _ = state.runner.update_weights_from_tensor([("weight", torch.full((1, 1), 9.0))], "direct")
    assert success and torch.equal(state.model.weight, torch.full((1, 1), 9.0))
    assert state.owner.cache is state.cache and not state.cache.retired and not state.owner.updating


@pytest.mark.parametrize(
    "method",
    [
        "receive_weights_from_distributed",
        "load_weights_from_distributed",
        "update_weights_from_tensor",
        "update_weights_from_ipc",
    ],
)
def test_selected_non_disk_entrypoints_reject_before_touching_self(method, monkeypatch):
    monkeypatch.setattr(runtime_context, "get_mm", lambda: NS(one_model_vision_tail_graph=True))
    function = getattr(updater.WeightUpdater, method)
    kwargs = {
        name: None
        for name, parameter in inspect.signature(function).parameters.items()
        if name != "self" and parameter.default is inspect.Parameter.empty
    }
    with pytest.raises(vision.UnsupportedCapture, match="drained disk or full-base P2P"):
        function(object(), **kwargs)


@pytest.fixture
def p2p_transaction(transaction, monkeypatch):
    """Use the native scheduler and runner updater, replacing device execution."""
    state = transaction
    state.idle = True
    state.published = {
        name: (parameter.data_ptr(), parameter.numel(), parameter.element_size())
        for name, parameter in state.model.named_parameters()
    }
    state.runner = replace(
        state.runner,
        get_model_runner=lambda: NS(remote_instance_weight_transporter=NS(weight_info=state.published)),
    )

    def post_load(model):
        assert state.owner.updating is state.selected
        state.events.append("post_load")

    def postprocess(model, device):
        assert state.owner.updating is state.selected
        state.events.append("postprocess")

    monkeypatch.setattr(updater, "post_load_weights", post_load)
    monkeypatch.setattr(updater.DefaultModelLoader, "postprocess_weights", postprocess, raising=False)
    monkeypatch.setattr(
        updater, "refresh_gemma_weights", lambda model: pytest.fail("P2P must execute native post_load_weights")
    )
    monkeypatch.setattr(scheduler_updater, "get_mm", lambda: NS(one_model_vision_tail_graph=state.selected))
    monkeypatch.setattr(scheduler_updater, "get_parallel", lambda: NS(tp_group=NS(cpu_group=None)))
    monkeypatch.setattr(scheduler_updater, "vision_tail_owner", lambda model: state.owner)
    monkeypatch.setattr(
        torch, "get_device_module", lambda: NS(synchronize=lambda: state.events.append("begin_synchronize"))
    )
    monkeypatch.setattr(torch.distributed, "barrier", lambda **kwargs: state.events.append("barrier"))

    def record_version(*, new_version):
        assert not state.owner.updating

    state.scheduler = NS(
        _engine_paused=True,
        _pause_started_at=None,
        disaggregation_mode=None,
        record_weight_version_change=record_version,
    )
    state.manager = scheduler_updater.SchedulerWeightUpdaterManager(
        tp_worker=NS(weight_update_runners=lambda: [("target", NS(weight_updater=state.runner))]),
        draft_worker=None,
        memory_saver_adapter=None,
        flush_cache=lambda **kwargs: pytest.fail("The publication session must already be drained"),
        is_fully_idle=lambda **kwargs: state.idle,
        scheduler=state.scheduler,
    )
    state.scheduler.weight_updater = state.manager
    return state


def _continue_generation(state):
    scheduler.Scheduler.continue_generation(state.scheduler, ContinueGenerationReqInput(torch_empty_cache=False))


def test_native_p2p_session_retires_graph_after_postprocessing_and_storage_checks(p2p_transaction):
    state = p2p_transaction
    pointer, version = state.model.weight.data_ptr(), state.model.weight._version
    assert state.manager.begin_weight_update(BeginWeightUpdateReqInput()).success
    assert state.owner.updating and state.cache.retired
    with pytest.raises(vision.UnsupportedCapture, match="open weight-update session"):
        _continue_generation(state)
    with pytest.raises(vision.UnsupportedCapture, match="retired"):
        state.cache.run(None)
    # RDMA writes do not increment the destination tensor's PyTorch version.
    updated = torch.full_like(state.model.weight, 9.0 + 2**-18)
    state.model.weight.data.copy_(updated)
    assert state.manager.end_weight_update(EndWeightUpdateReqInput()).success
    assert state.model.weight.data_ptr() == pointer and state.model.weight._version == version
    assert state.model.weight.dtype == torch.float32 and torch.equal(state.model.weight, updated)
    assert state.events == [
        "restore",
        "begin_synchronize",
        "barrier",
        "post_load",
        "postprocess",
        "synchronize",
        "barrier",
    ]
    assert state.owner.generation == 1 and state.owner.cache is None
    assert state.cache.retired and not state.owner.updating and state.manager._session is None
    _continue_generation(state)
    assert not state.scheduler._engine_paused and not torch.cuda.is_initialized()


@pytest.mark.parametrize(
    "failure",
    ["restore", "begin_synchronize", "post_load", "postprocess", "storage_begin", "storage_end", "synchronize"],
)
def test_native_p2p_failure_keeps_generation_blocked(p2p_transaction, monkeypatch, failure):
    state = p2p_transaction

    def fail(*args):
        raise RuntimeError(f"{failure} failed")

    if failure == "restore":
        monkeypatch.setattr(updater.DefaultModelLoader, "restore_weights_before_loading", fail)
    elif failure == "begin_synchronize":
        monkeypatch.setattr(torch, "get_device_module", lambda: NS(synchronize=fail))
    elif failure == "post_load":
        monkeypatch.setattr(updater, "post_load_weights", fail)
    elif failure == "postprocess":
        monkeypatch.setattr(updater.DefaultModelLoader, "postprocess_weights", fail)
    elif failure == "synchronize":
        monkeypatch.setattr(torch.cuda, "synchronize", fail)
    if failure == "storage_begin":
        state.model.weight = torch.nn.Parameter(torch.ones(1, 1), requires_grad=False)
    begin_fails = failure in ("restore", "begin_synchronize", "storage_begin")
    error = AssertionError if failure.startswith("storage_") else RuntimeError
    message = "moved published parameters" if failure.startswith("storage_") else f"{failure} failed"
    if begin_fails:
        with pytest.raises(error, match=message):
            state.manager.begin_weight_update(BeginWeightUpdateReqInput())
    else:
        assert state.manager.begin_weight_update(BeginWeightUpdateReqInput()).success
        if failure == "storage_end":
            state.model.weight = torch.nn.Parameter(torch.ones(1, 1), requires_grad=False)
        with pytest.raises(error, match=message):
            state.manager.end_weight_update(EndWeightUpdateReqInput())
    assert state.owner.updating and state.owner.generation == 0
    assert state.owner.cache is state.cache and state.cache.retired
    with pytest.raises(vision.UnsupportedCapture):
        _continue_generation(state)
    assert state.scheduler._engine_paused


def test_native_p2p_abort_never_postprocesses_or_reenables_partial_weights(p2p_transaction):
    state = p2p_transaction
    assert state.manager.begin_weight_update(BeginWeightUpdateReqInput()).success
    state.model.weight.data.fill_(19.0)
    with pytest.raises(vision.UnsupportedCapture, match="cannot be rolled back"):
        state.manager.end_weight_update(EndWeightUpdateReqInput(abort=True))
    assert "post_load" not in state.events and "postprocess" not in state.events
    assert state.owner.updating and state.owner.generation == 0 and state.cache.retired
    with pytest.raises(vision.UnsupportedCapture, match="open weight-update session"):
        _continue_generation(state)
    assert state.scheduler._engine_paused


@pytest.mark.parametrize("paused,idle", [(False, True), (True, False)])
def test_native_p2p_rejects_undrained_begin_before_touching_weights(p2p_transaction, paused, idle):
    state = p2p_transaction
    state.scheduler._engine_paused, state.idle = paused, idle
    with pytest.raises(vision.UnsupportedCapture, match="paused, drained"):
        state.manager.begin_weight_update(BeginWeightUpdateReqInput())
    assert not state.events and not state.owner.updating and not state.cache.retired


def test_native_p2p_rejects_adapter_only_begin(p2p_transaction):
    state = p2p_transaction
    with pytest.raises(vision.UnsupportedCapture, match="full-base"):
        state.manager.begin_weight_update(BeginWeightUpdateReqInput(sync_base=False))
    assert not state.events and not state.owner.updating


@pytest.mark.parametrize("with_stash", [False, True])
def test_native_p2p_rejects_streamed_adapters_before_cache_completion(p2p_transaction, with_stash):
    state = p2p_transaction
    assert state.manager.begin_weight_update(BeginWeightUpdateReqInput()).success
    if with_stash:
        state.manager._lora_stash = {"adapter": {"weight": torch.ones(1)}}
    request = EndWeightUpdateReqInput(expected_lora_checksums=None if with_stash else {})
    with pytest.raises(vision.UnsupportedCapture, match="without streamed adapters"):
        state.manager.end_weight_update(request)
    assert state.owner.updating and state.cache.retired and "post_load" not in state.events
    with pytest.raises(vision.UnsupportedCapture):
        _continue_generation(state)


def test_native_p2p_rejects_unbalanced_session_requests(p2p_transaction):
    state = p2p_transaction
    assert not state.manager.end_weight_update(EndWeightUpdateReqInput()).success
    assert not state.events and not state.owner.updating
    assert state.manager.begin_weight_update(BeginWeightUpdateReqInput()).success
    events = state.events.copy()
    assert not state.manager.begin_weight_update(BeginWeightUpdateReqInput()).success
    assert state.events == events


def test_disabled_native_p2p_preserves_upstream_session(p2p_transaction):
    state = p2p_transaction
    state.selected = False
    assert state.manager.begin_weight_update(BeginWeightUpdateReqInput()).success
    assert state.manager.end_weight_update(EndWeightUpdateReqInput()).success
    assert state.events == ["restore", "begin_synchronize", "barrier", "post_load", "postprocess", "barrier"]
    assert state.owner.cache is state.cache and not state.cache.retired and not state.owner.updating
    _continue_generation(state)
    assert not state.scheduler._engine_paused


def test_native_p2p_lazily_recaptures_after_success(p2p_transaction, monkeypatch):
    from sglang.srt.layers.attention.vision import VisionFlash3Attention
    from sglang.srt.models.qwen3_vl import Qwen3_VisionBlock, Qwen3VLMoeVisionModel

    model = object.__new__(Qwen3VLMoeVisionModel)
    torch.nn.Module.__init__(model)
    model.patch_embed = torch.nn.Module()
    model.patch_embed.proj = torch.nn.Linear(1, 1, bias=False, dtype=torch.bfloat16)
    model.use_data_parallel = False
    block = object.__new__(Qwen3_VisionBlock)
    torch.nn.Module.__init__(block)
    block.attn = NS(qkv_backend=object.__new__(VisionFlash3Attention), tp_size=1, aux_stream=None)
    model.blocks = torch.nn.ModuleList([block])
    generations = []

    class Cache:
        def __init__(self, *args):
            self.retired = False
            generations.append(self)

        def run(self, inputs):
            assert not self.retired
            return inputs.x.clone()

        def retire(self):
            self.retired = True

    monkeypatch.setattr(vision, "ExactTailCache", Cache)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    state = p2p_transaction
    owner = state.owner
    owner.model, owner.cache = model, None
    value = torch.tensor([1.0])
    first = owner.run(value, None, None, None, None, [(1, 2, 4)])
    assert len(generations) == 1
    assert state.manager.begin_weight_update(BeginWeightUpdateReqInput()).success
    assert state.manager.end_weight_update(EndWeightUpdateReqInput()).success
    assert generations[0].retired and owner.cache is None and len(generations) == 1
    value.fill_(2)
    second = owner.run(value, None, None, None, None, [(1, 2, 4)])
    assert len(generations) == 2 and torch.equal(first, torch.tensor([1.0]))
    assert torch.equal(second, value) and first.data_ptr() != second.data_ptr()
    with pytest.raises(vision.UnsupportedCapture, match="active weight update"):
        owner.complete_weight_update()
