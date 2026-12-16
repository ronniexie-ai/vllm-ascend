# SPDX-License-Identifier: Apache-2.0
import ctypes
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheLayout,
    KVCacheTensor,
    MambaSpec,
    create_kv_cache_views,
)
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

from tests.ut.simple_kv_offload.test_dma_lifetime import FakeEvent
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple import worker as worker_module
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.worker import SimpleCPUOffloadNPUWorker


def shared_layout(scale_first=False):
    nblocks, small_page, large_page, prefix = 4, 16, 64, 128
    column_stride = nblocks * (small_page + large_page)
    size = 2 * column_stride
    backing = (torch.arange(prefix + size + 64) % 113).to(torch.uint8)
    caches = {}
    expected_pages = []
    for column in range(2):
        start = prefix + column * column_stride
        keys = backing[start:].as_strided((nblocks, 2, 4), (small_page, 4, 1))
        scales = backing[start + 8 :].view(torch.float16).as_strided((nblocks, 2, 1), (small_page // 2, 1, 1))
        caches[f"layer{column}.indexer"] = (scales, keys) if scale_first else (keys, scales)
        caches[f"layer{column}.state"] = (
            backing[start:].view(torch.float32).as_strided((nblocks, 4), (small_page // 4, 1))
        )
        large_start = start + nblocks * small_page
        caches[f"layer{column}.attention"] = (
            backing[large_start:].view(torch.bfloat16).as_strided((nblocks, 2, 1, 16), (large_page // 2, 16, 16, 1))
        )
        expected_pages.extend(
            [
                backing[start : start + nblocks * small_page].view(nblocks, small_page),
                backing[large_start : large_start + nblocks * large_page].view(nblocks, large_page),
            ]
        )
    descriptors = [
        SimpleNamespace(
            size=size,
            layers=[f"layer{i}.{suffix}" for i in range(2)],
            layer_stride=column_stride,
            block_stride=page,
            offset=offset,
        )
        for suffix, page, offset in [
            ("indexer", small_page, 0),
            ("attention", large_page, nblocks * small_page),
            ("state", small_page, 0),
        ]
    ]
    config = SimpleNamespace(num_blocks=nblocks, kv_cache_tensors=descriptors)
    return backing, caches, config, expected_pages


def make_worker(monkeypatch, config):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Stream=lambda: object()), raising=False)
    monkeypatch.setattr(worker_module, "is_pin_memory_available", lambda: False)
    worker = SimpleCPUOffloadNPUWorker.__new__(SimpleCPUOffloadNPUWorker)
    worker.kv_cache_config = config
    worker.cpu_capacity_bytes = 3200
    worker._backend = MagicMock()
    return worker


@pytest.mark.parametrize("scale_first", [False, True])
def test_registration_keeps_distinct_grids_and_merges_inner_page_aliases(monkeypatch, scale_first):
    _, caches, config, expected = shared_layout(scale_first)
    worker = make_worker(monkeypatch, config)
    worker.register_kv_caches(caches)
    actual = list(worker.gpu_kv_caches.values())
    assert len(actual) == 4
    assert {(t.data_ptr(), tuple(t.shape)) for t in actual} == {(t.data_ptr(), tuple(t.shape)) for t in expected}
    assert worker.num_cpu_blocks == 20


@pytest.mark.parametrize("scale_first", [False, True])
def test_offloaded_prefix_restores_every_shared_layer_after_page_reuse(monkeypatch, scale_first):
    backing, caches, config, expected = shared_layout(scale_first)
    saved = [page.clone() for page in expected]
    worker = make_worker(monkeypatch, config)
    worker.register_kv_caches(caches)
    source = torch.tensor([1, 3])
    cpu = torch.tensor([0, 1])
    target = torch.tensor([0, 2])
    for name, view in worker.gpu_kv_caches.items():
        worker.cpu_kv_caches[name].index_copy_(0, cpu, view.index_select(0, source))
    backing.fill_(90)
    for name, view in worker.gpu_kv_caches.items():
        view.index_copy_(0, target, worker.cpu_kv_caches[name].index_select(0, cpu))
    for actual, original in zip(expected, saved):
        assert torch.equal(actual.index_select(0, target), original.index_select(0, source))
        assert torch.all(actual.index_select(0, source) == 90)
    assert torch.all(backing[:128] == 90)
    assert torch.all(backing[-64:] == 90)


@pytest.mark.parametrize("kernel_block_size", [128, 64])
def test_configured_page_view_accepts_kernel_block_split(dma_runtime, kernel_block_size):
    """A logical scheduler page may contain multiple kernel pages."""
    num_blocks = 2
    spec = FullAttentionSpec(block_size=256, num_kv_heads=1, head_size=1, dtype=torch.uint8)
    page_size = spec.page_size_bytes
    descriptor = KVCacheTensor(
        size=num_blocks * page_size,
        layers=["split"],
        layer_stride=num_blocks * page_size,
        block_stride=page_size,
    )
    backing = torch.arange(descriptor.size, dtype=torch.uint8)
    cache = create_kv_cache_views(
        backing.view(torch.int8),
        spec,
        num_blocks,
        KVCacheLayout.LBNHC,
        descriptor,
        kernel_block_size=kernel_block_size,
    )[0]
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[descriptor],
        kv_cache_groups=[KVCacheGroupSpec(["split"], spec)],
    )
    worker = SimpleCPUOffloadNPUWorker(None, config, page_size * 8)
    saved = backing.clone()
    try:
        worker.register_kv_caches({"split": cache})
        assert list(worker.gpu_kv_caches.values())[0].shape == (num_blocks, page_size)
        worker._backend.launch_copy([1], [0], True, 1, worker._store_events)
        worker._flush_and_sync_all()
        backing.fill_(99)
        worker._backend.launch_copy([0], [0], False, 1, worker._load_events)
        worker._flush_and_sync_all()
        assert torch.equal(backing[:page_size], saved[page_size:])
        assert torch.all(backing[page_size:] == 99)
    finally:
        worker._backend.shutdown()


def test_configured_page_view_must_fit_backing_allocation(monkeypatch):
    _, caches, config, _ = shared_layout()
    config.kv_cache_tensors[0].block_stride = 2048
    worker = make_worker(monkeypatch, config)
    with pytest.raises(ValueError, match="backing"):
        worker.register_kv_caches(caches)
    worker._backend.init.assert_not_called()


@pytest.fixture
def dma_runtime(monkeypatch):
    """Only the NPU boundary is fake; use the production copy thread and descriptors."""
    stream = SimpleNamespace(wait_event=lambda event: None, synchronize=lambda: None)
    for name, value in dict(
        Stream=lambda: stream,
        Event=FakeEvent,
        current_stream=lambda: stream,
        stream=lambda _: nullcontext(),
        set_device=lambda _: None,
    ).items():
        monkeypatch.setattr(torch.npu, name, value)
    monkeypatch.setattr(worker_module, "is_pin_memory_available", lambda: False)

    regions = []
    original_init = worker_module.NPUDmaCopyBackend.init

    def track_buffers(backend, gpu, cpu, *args):
        for tensor in [*gpu.values(), *cpu.values()]:
            storage = tensor.untyped_storage()
            regions.append((storage.data_ptr(), storage.data_ptr() + storage.nbytes()))
        return original_init(backend, gpu, cpu, *args)

    monkeypatch.setattr(worker_module.NPUDmaCopyBackend, "init", track_buffers)

    def copy(src, dst, sizes, direction):
        for source, target, size in zip(src.tolist(), dst.tolist(), sizes.tolist(), strict=True):
            assert any(start <= source and source + size <= end for start, end in regions)
            assert any(start <= target and target + size <= end for start, end in regions)
            ctypes.memmove(target, source, size)

    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", copy, raising=False)


def runtime_layout(layout, nblocks, reverse=False):
    backings, grids, caches = [], [], {}

    def allocate(count, width):
        backing = torch.zeros(13 + count * width + 19, dtype=torch.uint8)
        backing.copy_((torch.arange(backing.numel()) % 251).to(torch.uint8))
        backings.append(backing)
        return backing[13:-19].view(count, width)

    if layout in ("split-kv", "split-layers"):
        first, second = allocate(nblocks, 8), allocate(nblocks, 8)
        grids += [first, second]
        caches = {"a": (first, second)} if layout == "split-kv" else {"a": first, "b": second}
        descriptors = [
            KVCacheTensor(
                size=nblocks * 16,
                layers=list(caches),
                layer_stride=nblocks * (16 if layout == "split-kv" else 8),
                block_stride=16 if layout == "split-kv" else 8,
            )
        ]
    elif layout == "same-storage-planes":
        raw = allocate(2 * nblocks, 8)
        first, second = raw[:nblocks], raw[nblocks:]
        grids += [first, second]
        caches = {"a": (first, second)}
        descriptors = [KVCacheTensor(size=nblocks * 16, layers=["a"], layer_stride=nblocks * 16, block_stride=16)]
    elif layout == "interleaved-kv":
        raw = allocate(nblocks, 16)
        grids.append(raw)
        caches = {"a": (raw[:, :8], raw[:, 8:])}
        descriptors = [KVCacheTensor(size=nblocks * 16, layers=["a"], layer_stride=nblocks * 16, block_stride=16)]
    elif layout in ("shared-layers", "mixed", "mixed-one-descriptor"):
        raw = allocate(2 * nblocks, 8)
        grids += [raw[:nblocks], raw[nblocks:]]
        caches = {"a": grids[0], "b": grids[1]}
        descriptors = [KVCacheTensor(size=nblocks * 16, layers=["a", "b"], layer_stride=nblocks * 8, block_stride=8)]
        if layout.startswith("mixed"):
            c, d = allocate(nblocks, 8), allocate(nblocks, 8)
            grids += [c, d]
            caches.update(c=c, d=d)
            if layout == "mixed-one-descriptor":
                descriptors[0].layers += ["c", "d"]
            else:
                descriptors.append(
                    KVCacheTensor(size=nblocks * 32, layers=["c", "d"], layer_stride=nblocks * 8, block_stride=8)
                )
            descriptors[0].size = nblocks * 32
    else:
        raise AssertionError(layout)
    if reverse:
        caches = {
            name: tuple(reversed(value)) if isinstance(value, tuple) else value
            for name, value in reversed(list(caches.items()))
        }
    spec = FullAttentionSpec(block_size=1, num_kv_heads=1, head_size=4, dtype=torch.uint8)
    config = KVCacheConfig(
        num_blocks=nblocks, kv_cache_tensors=descriptors, kv_cache_groups=[KVCacheGroupSpec(list(caches), spec)]
    )
    return backings, grids, caches, config


@pytest.mark.parametrize(
    "layout",
    [
        "split-kv",
        "split-layers",
        "same-storage-planes",
        "interleaved-kv",
        "shared-layers",
        "mixed",
        "mixed-one-descriptor",
    ],
)
@pytest.mark.parametrize("nblocks", [1, 2, 4, 9])
@pytest.mark.parametrize("reverse", [False, True])
def test_runtime_layout_roundtrip_preserves_all_planes_and_guards(dma_runtime, layout, nblocks, reverse):
    backings, grids, caches, config = runtime_layout(layout, nblocks, reverse)
    snapshots = [grid.clone() for grid in grids]
    bytes_per_block = sum(grid.shape[1] for grid in grids)
    worker = SimpleCPUOffloadNPUWorker(None, config, 7 * bytes_per_block)
    try:
        worker.register_kv_caches(caches)
        cpu_config = SimpleCPUOffloadScheduler._derive_cpu_config(config, worker.cpu_capacity_bytes)
        assert worker.num_cpu_blocks == cpu_config.num_blocks == 7
        source = list(dict.fromkeys([0, nblocks - 1]))
        target = list(reversed(source))
        cpu_ids = list(range(7 - len(source), 7))
        worker.bind_connector_metadata(
            SimpleCPUOffloadMetadata(store_event=1, store_gpu_blocks=source, store_cpu_blocks=cpu_ids)
        )
        worker.wait_for_save()
        worker._flush_and_sync_all()
        worker.get_finished(set())
        assert worker.build_connector_worker_meta().completed_store_events == {1: 1}
        worker.clear_connector_metadata()
        expected = {backing.data_ptr(): torch.full_like(backing, 99) for backing in backings}
        for backing in backings:
            backing.fill_(99)
        for grid, saved in zip(grids, snapshots, strict=True):
            result = expected[grid.untyped_storage().data_ptr()]
            offset = grid.storage_offset()
            result[offset : offset + grid.numel()].view_as(grid)[target] = saved[source]
        worker.bind_connector_metadata(
            SimpleCPUOffloadMetadata(
                load_event=2, load_cpu_blocks=cpu_ids, load_gpu_blocks=target, load_event_to_reqs={2: ["restore"]}
            )
        )
        worker.start_load_kv()
        worker._flush_and_sync_all()
        assert worker.get_finished(set()) == (None, {"restore"})
        for backing in backings:
            assert torch.equal(backing, expected[backing.data_ptr()]), layout
        assert len(worker.gpu_kv_caches) == len(grids)
        assert not worker._backend._keep_alive
    finally:
        worker._backend.shutdown()


@pytest.mark.parametrize("nblocks", [1, 2, 4])
def test_combined_attention_planes_use_second_block_axis(dma_runtime, nblocks):
    tensor = torch.arange(2 * nblocks * 8, dtype=torch.uint8).view(2, nblocks, 1, 1, 8)
    spec = FullAttentionSpec(block_size=1, num_kv_heads=1, head_size=8, dtype=torch.uint8)
    config = KVCacheConfig(
        num_blocks=nblocks,
        kv_cache_tensors=[
            KVCacheTensor(size=tensor.numel(), layers=["attn"], layer_stride=nblocks * 16, block_stride=16)
        ],
        kv_cache_groups=[KVCacheGroupSpec(["attn"], spec)],
    )
    worker = SimpleCPUOffloadNPUWorker(None, config, 128)
    try:
        worker.register_kv_caches({"attn": tensor})
        assert len(worker.gpu_kv_caches) == 2
        assert all(view.shape == (nblocks, 8) for view in worker.gpu_kv_caches.values())
        saved = tensor.clone()
        worker._backend.launch_copy([0], [0], True, 1, worker._store_events)
        worker._flush_and_sync_all()
        tensor.fill_(99)
        worker._backend.launch_copy([0], [nblocks - 1], False, 1, worker._load_events)
        worker._flush_and_sync_all()
        assert torch.equal(tensor[:, nblocks - 1], saved[:, 0])
        assert torch.all(tensor[:, : nblocks - 1] == 99)
    finally:
        worker._backend.shutdown()


def test_runtime_last_page_overflow_is_rejected_without_resizing_storage(dma_runtime):
    backing = torch.zeros(22, dtype=torch.uint8)
    cache = backing.as_strided((4, 4), (6, 1))
    config = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[])
    worker = SimpleCPUOffloadNPUWorker(None, config, 128)
    before = (backing.data_ptr(), backing.untyped_storage().nbytes())
    with pytest.raises(ValueError, match="backing allocation"):
        worker.register_kv_caches({"layer": cache})
    assert (backing.data_ptr(), backing.untyped_storage().nbytes()) == before
    assert worker._backend._thread is None


@pytest.mark.parametrize("kind", ["empty", "overlap", "zero-stride"])
def test_invalid_runtime_layout_is_rejected_before_dma(dma_runtime, kind):
    backing = torch.zeros(64, dtype=torch.uint8)
    value = [] if kind == "empty" else backing.as_strided((4, 8), (4 if kind == "overlap" else 0, 1))
    worker = SimpleCPUOffloadNPUWorker(None, KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]), 128)
    with pytest.raises(ValueError):
        worker.register_kv_caches({"layer": value})
    assert worker._backend._thread is None


def test_mamba_state_with_two_blocks_is_not_mistaken_for_stacked_kv(dma_runtime):
    tensor = torch.arange(32, dtype=torch.uint8).view(2, 2, 1, 1, 8)
    spec = MambaSpec(block_size=16, shapes=((2, 1, 1, 8),), dtypes=(torch.uint8,), mamba_cache_mode="none")
    config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[KVCacheTensor(size=32, layers=["state"], layer_stride=32, block_stride=16)],
        kv_cache_groups=[KVCacheGroupSpec(["state"], spec)],
    )
    worker = SimpleCPUOffloadNPUWorker(None, config, 128)
    try:
        worker.register_kv_caches({"state": tensor})
        assert [tuple(v.shape) for v in worker.gpu_kv_caches.values()] == [(2, 16)]
        saved = tensor[0].clone()
        worker._backend.launch_copy([0], [0], True, 1, worker._store_events)
        worker._flush_and_sync_all()
        tensor.fill_(99)
        worker._backend.launch_copy([0], [1], False, 1, worker._load_events)
        worker._flush_and_sync_all()
        assert torch.equal(tensor[1], saved)
        assert torch.all(tensor[0] == 99)
    finally:
        worker._backend.shutdown()


def test_ambiguous_layout_without_spec_fails_before_dma(dma_runtime):
    worker = SimpleCPUOffloadNPUWorker(None, KVCacheConfig(num_blocks=2, kv_cache_tensors=[], kv_cache_groups=[]), 128)
    with pytest.raises(ValueError, match="Ambiguous"):
        worker.register_kv_caches({"unknown": torch.zeros(2, 2, 1, 1, 8)})
    assert worker._backend._thread is None


def test_generated_plane_names_cannot_hide_an_independent_layer(dma_runtime):
    a, b, c = (torch.full((4, 8), value, dtype=torch.uint8) for value in [11, 22, 33])
    worker = SimpleCPUOffloadNPUWorker(None, KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]), 128)
    try:
        worker.register_kv_caches({"a": (a, b), "a.1": c})
        assert len(worker.gpu_kv_caches) == 3
        worker._backend.launch_copy([0], [0], True, 1, worker._store_events)
        worker._flush_and_sync_all()
        for tensor in (a, b, c):
            tensor.fill_(99)
        worker._backend.launch_copy([0], [3], False, 1, worker._load_events)
        worker._flush_and_sync_all()
        assert [int(t[3, 0]) for t in (a, b, c)] == [11, 22, 33]
    finally:
        worker._backend.shutdown()


def test_runtime_alias_of_configured_page_does_not_double_capacity(dma_runtime):
    _, grids, caches, config = runtime_layout("shared-layers", 4)
    caches["extra-alias"] = caches["a"]
    worker = SimpleCPUOffloadNPUWorker(None, config, 160)
    try:
        worker.register_kv_caches(caches)
        assert len(worker.gpu_kv_caches) == len(grids) == 2
        assert worker.num_cpu_blocks == 10
    finally:
        worker._backend.shutdown()


def test_shifted_full_page_alias_is_rejected_before_dma(dma_runtime):
    storage = torch.zeros(80, dtype=torch.uint8)
    caches = {"a": storage[:64].view(4, 16), "b": storage[8:72].view(4, 16)}
    worker = SimpleCPUOffloadNPUWorker(None, KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[]), 128)
    with pytest.raises(ValueError, match="page boundary"):
        worker.register_kv_caches(caches)
    assert worker._backend._thread is None


@pytest.mark.parametrize("nblocks", [1, 4])
@pytest.mark.parametrize("scale_first", [False, True])
def test_independent_indexer_key_and_scale_restore_different_dtypes(dma_runtime, nblocks, scale_first):
    key = torch.full((nblocks, 4, 1, 8), 11, dtype=torch.int8)
    scale = torch.full((nblocks, 4, 1, 1), 22, dtype=torch.float16)
    spec = AscendSFAIndexerCacheSpec(
        block_size=4, num_kv_heads=1, head_size=8, dtype=torch.int8, scale_dim=1, scale_dtype=torch.float16
    )
    page = spec.page_size_bytes
    config = KVCacheConfig(
        num_blocks=nblocks,
        kv_cache_tensors=[
            KVCacheTensor(size=nblocks * page, layers=["indexer"], layer_stride=nblocks * page, block_stride=page)
        ],
        kv_cache_groups=[KVCacheGroupSpec(["indexer"], spec)],
    )
    worker = SimpleCPUOffloadNPUWorker(None, config, page * 8)
    try:
        worker.register_kv_caches({"indexer": (scale, key) if scale_first else (key, scale)})
        assert worker.num_cpu_blocks == 8
        assert len(worker.gpu_kv_caches) == 2
        worker._backend.launch_copy([0], [7], True, 1, worker._store_events)
        worker._flush_and_sync_all()
        key.fill_(99)
        scale.fill_(99)
        worker._backend.launch_copy([7], [nblocks - 1], False, 1, worker._load_events)
        worker._flush_and_sync_all()
        assert torch.all(key[nblocks - 1] == 11)
        assert torch.all(scale[nblocks - 1] == 22)
        assert torch.all(key[: nblocks - 1] == 99)
        assert torch.all(scale[: nblocks - 1] == 99)
    finally:
        worker._backend.shutdown()
