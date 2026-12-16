# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import builtins
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm import SamplingParams, platforms
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock, get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MLAAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler, StoreRequestState
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

from tests.ut.kv_offload.utils import create_vllm_config
from tests.ut.simple_kv_offload.test_shared_storage_offload import (
    dma_runtime,  # noqa: F401
    make_worker,
    shared_layout,
)
from vllm_ascend.core.kv_cache_interface import register_ascend_kv_cache_specs
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple import (
    simple_cpu_offload_connector as connector_module,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple import worker as worker_module
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.simple_cpu_offload_connector import (
    AscendSimpleCPUOffloadConnector,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.worker import (
    SimpleCPUOffloadNPUWorker,
    _flatten_kv_value,
)


def test_factory_registration_uses_consolidated_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_ascend.distributed.kv_transfer import register_connector

    registrations: dict[str, tuple[str, str]] = {}

    def capture_registration(cls, name: str, module_path: str, class_name: str) -> None:
        registrations[name] = (module_path, class_name)

    # Keep the test independent of whether the vLLM plugin was already loaded
    # by the current pytest environment.
    monkeypatch.setattr(KVConnectorFactory, "_registry", {})
    monkeypatch.setattr(
        KVConnectorFactory,
        "register_connector",
        classmethod(capture_registration),
    )
    register_connector()

    assert registrations["SimpleCPUOffloadConnector"] == (
        "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.simple_cpu_offload_connector",
        "AscendSimpleCPUOffloadConnector",
    )


@pytest.mark.parametrize(
    ("role", "has_upstream_worker", "expect_npu_worker"),
    [
        (KVConnectorRole.WORKER, True, True),
        (KVConnectorRole.WORKER, False, False),
        (KVConnectorRole.SCHEDULER, False, False),
    ],
)
def test_connector_only_replaces_enabled_worker(
    monkeypatch: pytest.MonkeyPatch,
    role: KVConnectorRole,
    has_upstream_worker: bool,
    expect_npu_worker: bool,
) -> None:
    upstream_worker = SimpleNamespace(cpu_capacity_bytes=512) if has_upstream_worker else None

    def fake_upstream_init(self, vllm_config, connector_role, kv_cache_config):
        self.worker_handler = upstream_worker

    created: list[tuple[object, object, int]] = []
    npu_worker = object()

    def fake_npu_worker(vllm_config, kv_cache_config, cpu_capacity):
        created.append((vllm_config, kv_cache_config, cpu_capacity))
        return npu_worker

    monkeypatch.setattr(SimpleCPUOffloadConnector, "__init__", fake_upstream_init)
    monkeypatch.setattr(
        connector_module,
        "SimpleCPUOffloadNPUWorker",
        fake_npu_worker,
    )

    config = object()
    kv_cache_config = object()
    connector = AscendSimpleCPUOffloadConnector(config, role, kv_cache_config)

    if expect_npu_worker:
        assert connector.worker_handler is npu_worker
        assert created == [(config, kv_cache_config, 512)]
    else:
        assert connector.worker_handler is upstream_worker
        assert not created


def test_flatten_kv_value_preserves_separate_kv_tensors() -> None:
    key_cache = torch.empty(2, 4)
    value_cache = torch.empty(2, 4)

    flattened = _flatten_kv_value(key_cache)
    assert len(flattened) == 1
    assert flattened[0] is key_cache

    flattened = _flatten_kv_value((key_cache, value_cache))
    assert len(flattened) == 2
    assert flattened[0] is key_cache
    assert flattened[1] is value_cache


def test_build_block_views_uses_tensor_offset_not_whole_storage() -> None:
    # Simulate the aligned allocation used by NPUModelRunner: the visible
    # cache starts inside a larger storage containing leading/trailing padding.
    allocation = torch.arange(64, dtype=torch.uint8)
    cache = allocation[7:31].view(4, 6)

    views = SimpleCPUOffloadNPUWorker._build_block_views("layer", cache, num_blocks=4)

    assert list(views) == ["layer"]
    assert views["layer"].shape == (4, 6)
    assert views["layer"].data_ptr() == cache.data_ptr()
    assert torch.equal(views["layer"], cache)


def test_build_block_views_splits_outer_kv_segments() -> None:
    cache = torch.arange(48, dtype=torch.uint8).view(2, 4, 6)

    views = SimpleCPUOffloadNPUWorker._build_block_views("layer", cache, num_blocks=4)

    assert list(views) == ["layer.0", "layer.1"]
    assert views["layer.0"].shape == (4, 6)
    assert views["layer.1"].shape == (4, 6)
    assert torch.equal(views["layer.0"], cache[0])
    assert torch.equal(views["layer.1"], cache[1])


def test_register_kv_caches_keeps_separate_kv_and_initializes_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeBackend:
        def __init__(self) -> None:
            self.init_args: tuple[object, ...] | None = None

        def init(self, *args) -> None:
            self.init_args = args

    load_stream = object()
    store_stream = object()
    streams = iter((load_stream, store_stream))
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(Stream=lambda: next(streams)),
        raising=False,
    )
    monkeypatch.setattr(worker_module, "is_pin_memory_available", lambda: False)

    worker = SimpleCPUOffloadNPUWorker.__new__(SimpleCPUOffloadNPUWorker)
    worker.kv_cache_config = SimpleNamespace(num_blocks=4)
    worker.cpu_capacity_bytes = 96
    worker._backend = FakeBackend()

    key_cache = torch.empty(4, 6, dtype=torch.uint8)
    value_cache = torch.empty(4, 6, dtype=torch.uint8)
    worker.register_kv_caches({"layer": (key_cache, value_cache)})

    assert worker.num_cpu_blocks == 8
    assert list(worker.gpu_kv_caches) == ["layer", "layer.1"]
    assert worker.cpu_kv_caches["layer"].shape == (8, 6)
    assert worker.cpu_kv_caches["layer.1"].shape == (8, 6)
    assert worker.load_stream is load_stream
    assert worker.store_stream is store_stream
    assert worker._backend.init_args == (
        worker.gpu_kv_caches,
        worker.cpu_kv_caches,
        key_cache.device,
        load_stream,
        store_stream,
    )


def test_wait_for_save_records_store_barrier_on_npu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeEvent:
        def __init__(self) -> None:
            self.recorded_stream = None

        def record(self, stream) -> None:
            self.recorded_stream = stream

    class RecordingBackend:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def launch_copy(self, *args, **kwargs) -> None:
            self.calls.append(kwargs)

    current_stream = object()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(Event=FakeEvent, current_stream=lambda: current_stream),
        raising=False,
    )

    worker = SimpleCPUOffloadNPUWorker.__new__(SimpleCPUOffloadNPUWorker)
    worker._backend = RecordingBackend()
    worker._connector_metadata = SimpleCPUOffloadMetadata(
        load_event=1,
        load_gpu_blocks=[2],
        load_cpu_blocks=[3],
        store_event=4,
        store_gpu_blocks=[5],
        store_cpu_blocks=[6],
    )
    worker._store_compute_done = None
    worker._store_submitted = False
    worker._load_events = []
    worker._store_events = []
    worker._pending_load_event_indices = set()
    worker._pending_store_event_indices = set()
    worker._completed_store_events = {}

    worker.start_load_kv()
    worker.wait_for_save()
    worker.wait_for_save()
    assert len(worker._backend.calls) == 2

    load_call, store_call = worker._backend.calls
    assert load_call["is_store"] is False
    assert "wait_event" not in load_call
    assert store_call["is_store"] is True
    store_event = store_call["wait_event"]
    assert isinstance(store_event, FakeEvent)
    assert store_event.recorded_stream is current_stream


def independent_slot_config(page_sizes, wrapped=False):
    spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=8, dtype=torch.bfloat16, model_version="deepseek_v41"
    )
    if wrapped:
        spec = UniformTypeKVCacheSpecs.from_specs({"layer0": spec})
    return KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[
            KVCacheTensor(size=8 * page, layers=[f"layer{i}"], layer_stride=0, block_stride=page, offset=0)
            for i, page in enumerate(page_sizes)
        ],
        kv_cache_groups=[KVCacheGroupSpec(["layer0"], spec)],
        prefix_cache_retention_interval=128,
    )


@pytest.mark.parametrize("page_sizes", [(64, 64, 64, 64), (16, 32, 64, 128)])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("capacity_blocks,remainder", [(1, -1), (1, 0), (7, 0), (7, 1)])
def test_independent_slot_cpu_capacity_matches_worker(monkeypatch, page_sizes, wrapped, capacity_blocks, remainder):
    config = independent_slot_config(page_sizes, wrapped)
    capacity = sum(page_sizes) * capacity_blocks + remainder
    worker = make_worker(monkeypatch, config)
    worker.cpu_capacity_bytes = capacity
    worker.register_kv_caches(
        {f"layer{i}": torch.zeros((8, size), dtype=torch.uint8) for i, size in enumerate(page_sizes)}
    )
    cpu_config = SimpleCPUOffloadScheduler._derive_cpu_config(config, capacity)
    expected = max(1, capacity // sum(page_sizes))
    assert cpu_config.num_blocks == worker.num_cpu_blocks == expected
    assert [tensor.size for tensor in cpu_config.kv_cache_tensors] == [expected * size for size in page_sizes]
    assert cpu_config.prefix_cache_retention_interval == 128
    assert config.num_blocks == 8
    assert [tensor.size for tensor in config.kv_cache_tensors] == [8 * size for size in page_sizes]


def test_shared_allocation_cpu_capacity_is_counted_once(monkeypatch):
    _, caches, shared_config, _ = shared_layout()
    config = KVCacheConfig(
        num_blocks=shared_config.num_blocks,
        kv_cache_tensors=[KVCacheTensor(**vars(tensor)) for tensor in shared_config.kv_cache_tensors],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["full"], FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
            )
        ],
    )
    worker = make_worker(monkeypatch, config)
    worker.register_kv_caches(caches)
    cpu_config = SimpleCPUOffloadScheduler._derive_cpu_config(config, worker.cpu_capacity_bytes)
    assert cpu_config.num_blocks == worker.num_cpu_blocks == 20


@pytest.mark.parametrize("field", ["offset", "layer_stride"])
def test_independent_slot_capacity_rejects_shared_placement(field):
    config = independent_slot_config((64, 64))
    setattr(config.kv_cache_tensors[0], field, 16)
    with pytest.raises(ValueError, match="independent backing allocation"):
        SimpleCPUOffloadScheduler._derive_cpu_config(config, 1024)


def test_non_npu_cpu_capacity_does_not_import_ascend_plugin(monkeypatch):
    # The generic CPU/GPU path must work without an Ascend installation.
    monkeypatch.setattr(platforms.current_platform, "device_type", "cuda")
    original_import = builtins.__import__

    def import_without_plugin(name, *args, **kwargs):
        if name.startswith("vllm_ascend"):
            raise AssertionError("generic offload imported Ascend")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_plugin)
    config = independent_slot_config((64, 64))
    cpu_config = SimpleCPUOffloadScheduler._derive_cpu_config(config, 1024)
    assert cpu_config.num_blocks == 16


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("hash_block_size", [32, 64, 128])
def test_eager_store_skips_private_state_before_hash_resolution(wrapped, hash_block_size):
    spec = CircularBufferSpec(block_size=32, num_kv_heads=1, head_size=8, dtype=torch.float32)
    if wrapped:
        spec = UniformTypeKVCacheSpecs.from_specs({"state": spec})
    config = KVCacheConfig(num_blocks=8, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec(["state"], spec)])
    scheduler = SimpleCPUOffloadScheduler.__new__(SimpleCPUOffloadScheduler)
    scheduler.cpu_kv_cache_config = config
    scheduler._gpu_block_pool = MagicMock(blocks={1: KVCacheBlock(block_id=1)})
    scheduler.cpu_block_pool = MagicMock()
    scheduler.cpu_block_pool.get_num_free_blocks.return_value = 8
    scheduler.cpu_coordinator = SimpleNamespace(
        enable_partial_hash_hits=False, single_type_managers=(CircularBufferManager.__new__(CircularBufferManager),)
    )
    scheduler.enable_kv_cache_events = False
    scheduler.hash_block_size = hash_block_size
    scheduler.block_size = 128
    scheduler.group_block_sizes = (32,)
    request = SimpleNamespace(num_computed_tokens=128, num_output_placeholders=0, block_hashes=[b"h"] * 4)
    state = StoreRequestState(request=request, block_ids=([1],), num_stored_blocks=[0])
    assert scheduler._select_eager_blocks_to_store(state, state.block_ids) == ([], [0], None)


def scheduler_config(wrapped, full_index=0, include_full=True):
    specs = [
        SlidingWindowSpec(block_size=64, num_kv_heads=1, head_size=8, dtype=torch.bfloat16, sliding_window=128),
        CircularBufferSpec(block_size=32, num_kv_heads=1, head_size=8, dtype=torch.float32),
    ]
    if include_full:
        specs.insert(
            full_index,
            MLAAttentionSpec(
                block_size=64, num_kv_heads=1, head_size=8, dtype=torch.bfloat16, model_version="deepseek_v41"
            ),
        )
    groups = [
        KVCacheGroupSpec([f"layer{i}"], UniformTypeKVCacheSpecs.from_specs({f"layer{i}": spec}) if wrapped else spec)
        for i, spec in enumerate(specs)
    ]
    return KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[
            KVCacheTensor(
                size=32 * spec.page_size_bytes, layers=[f"layer{i}"], layer_stride=0, block_stride=spec.page_size_bytes
            )
            for i, spec in enumerate(specs)
        ],
        kv_cache_groups=groups,
    )


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("full_index", [0, 1, 2])
@pytest.mark.parametrize("lazy", [False, True])
def test_scheduler_initialization_with_real_wrapped_groups(wrapped, full_index, lazy):
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    config = scheduler_config(wrapped, full_index)
    vconfig = create_vllm_config(
        block_size=64,
        max_num_batched_tokens=256,
        kv_transfer_config=KVTransferConfig(kv_connector="SimpleCPUOffloadConnector", kv_role="kv_both"),
    )
    capacity = sum(t.block_stride for t in config.kv_cache_tensors) * 16
    scheduler = SimpleCPUOffloadScheduler(
        vconfig, config, capacity, scheduler_block_size=64, hash_block_size=64, lazy_offload=lazy
    )
    assert scheduler.fa_gidx == full_index
    assert scheduler.fa_block_size == 64
    assert scheduler.num_cpu_blocks == 16
    assert len(scheduler.cpu_coordinator.single_type_managers) == 3
    assert scheduler.group_block_sizes[full_index] == 64
    if lazy:
        # Full attention: 4; window tail: 3; private ring estimate: 8;
        # the upstream watermark reserves twice the sum.
        assert scheduler._target_free == 30


@pytest.mark.parametrize("wrapped", [False, True])
def test_scheduler_rejects_layout_without_full_attention(wrapped):
    config = scheduler_config(wrapped, include_full=False)
    vconfig = create_vllm_config(block_size=64, max_num_batched_tokens=256)
    with pytest.raises(AssertionError):
        SimpleCPUOffloadScheduler(vconfig, config, 65536, scheduler_block_size=64, hash_block_size=64)


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("split_kv", [False, True])
@pytest.mark.usefixtures("dma_runtime")
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("prefix_blocks", [1, 2, 3])
def test_scheduler_worker_store_hit_and_load_roundtrip(wrapped, split_kv, lazy, prefix_blocks):
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    init_none_hash(sha256)
    block_size, gpu_blocks = 16, 16
    spec = FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=2, dtype=torch.uint8)
    group_spec = UniformTypeKVCacheSpecs.from_specs({"a": spec, "b": spec}) if wrapped else spec
    config = KVCacheConfig(
        num_blocks=gpu_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * gpu_blocks * spec.page_size_bytes,
                layers=["a", "b"],
                layer_stride=gpu_blocks * spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(["a", "b"], group_spec)],
    )
    vconfig = create_vllm_config(
        block_size=block_size,
        max_num_batched_tokens=256,
        kv_transfer_config=KVTransferConfig(kv_connector="SimpleCPUOffloadConnector", kv_role="kv_both"),
    )
    capacity = 8 * 2 * spec.page_size_bytes
    scheduler = SimpleCPUOffloadScheduler(
        vconfig, config, capacity, scheduler_block_size=block_size, hash_block_size=block_size, lazy_offload=lazy
    )
    pool = BlockPool(num_gpu_blocks=gpu_blocks, enable_caching=True, hash_block_size=block_size)
    scheduler.bind_gpu_block_pool(pool)
    caches = {}
    raw = torch.arange(2 * gpu_blocks * spec.page_size_bytes).to(torch.uint8).view(2, gpu_blocks, -1)
    for i, name in enumerate(["a", "b"]):
        key, value = raw[i, :, : spec.page_size_bytes // 2], raw[i, :, spec.page_size_bytes // 2 :]
        caches[name] = (key.clone(), value.clone()) if split_kv else (key, value)
    worker = SimpleCPUOffloadNPUWorker(vconfig, config, capacity)
    request = Request(
        request_id="warmup-中文",
        prompt_token_ids=list(range(prefix_blocks * block_size + 1)),
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )

    def scheduler_output(req, blocks, count):
        return SchedulerOutput(
            scheduled_new_reqs=[
                NewRequestData(
                    req_id=req.request_id,
                    prompt_token_ids=req.prompt_token_ids,
                    mm_features=[],
                    sampling_params=req.sampling_params,
                    pooling_params=None,
                    block_ids=blocks,
                    num_computed_tokens=0,
                    lora_request=None,
                )
            ],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={req.request_id: count},
            total_num_scheduled_tokens=count,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=[],
            preempted_req_ids=set(),
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
        )

    try:
        worker.register_kv_caches(caches)
        assert worker.num_cpu_blocks == scheduler.num_cpu_blocks == 8
        source_blocks = pool.get_new_blocks(prefix_blocks)
        pool.cache_full_blocks(
            request=request,
            blocks=source_blocks,
            num_cached_blocks=0,
            num_full_blocks=prefix_blocks,
            block_size=block_size,
            kv_cache_group_id=0,
        )
        request.num_computed_tokens = prefix_blocks * block_size
        kv_blocks = KVCacheBlocks(blocks=(source_blocks,))
        scheduler.update_state_after_alloc(request, kv_blocks, num_external_tokens=0)
        if lazy:
            pool.free_blocks(source_blocks)
        meta = scheduler.build_connector_meta(
            scheduler_output(request, kv_blocks.get_block_ids(), prefix_blocks * block_size)
        )
        assert meta.store_gpu_blocks
        snapshots = {name: [plane.clone() for plane in planes] for name, planes in caches.items()}
        worker.bind_connector_metadata(meta)
        worker.start_load_kv()
        worker.wait_for_save()
        worker._flush_and_sync_all()
        worker.get_finished(set())
        scheduler.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=worker.build_connector_worker_meta())
        )
        worker.clear_connector_metadata()
        if not lazy:
            pool.free_blocks(source_blocks)
        assert pool.reset_prefix_cache()
        for planes in caches.values():
            for plane in planes:
                plane.fill_(99)
        request2 = Request(
            request_id="reuse-😀",
            prompt_token_ids=request.prompt_token_ids,
            sampling_params=request.sampling_params,
            pooling_params=None,
            block_hasher=request._block_hasher,
        )
        hit, asynchronous = scheduler.get_num_new_matched_tokens(request2, num_computed_tokens=0)
        assert hit == prefix_blocks * block_size and asynchronous
        target_blocks = KVCacheBlocks(blocks=(pool.get_new_blocks(prefix_blocks),))
        scheduler.update_state_after_alloc(request2, target_blocks, num_external_tokens=hit)
        load = scheduler.build_connector_meta(scheduler_output(request2, target_blocks.get_block_ids(), 1))
        assert load.load_gpu_blocks and len(load.load_gpu_blocks) == len(load.load_cpu_blocks)
        worker.bind_connector_metadata(load)
        worker.start_load_kv()
        worker._flush_and_sync_all()
        _, completed = worker.get_finished(set())
        assert completed == {request2.request_id}
        scheduler.update_connector_output(KVConnectorOutput(finished_recving=completed))
        source_ids = [block.block_id for block in source_blocks]
        target_ids = target_blocks.get_block_ids()[0]
        for name, planes in caches.items():
            for actual, original in zip(planes, snapshots[name], strict=True):
                expected = torch.full_like(actual, 99)
                expected[target_ids] = original[source_ids]
                assert torch.equal(actual, expected)
        assert not worker._backend._keep_alive
    finally:
        worker._backend.shutdown()
