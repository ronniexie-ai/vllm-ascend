# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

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


def test_configured_page_view_must_fit_backing_allocation(monkeypatch):
    _, caches, config, _ = shared_layout()
    config.kv_cache_tensors[0].block_stride = 2048
    worker = make_worker(monkeypatch, config)
    with pytest.raises(ValueError, match="backing"):
        worker.register_kv_caches(caches)
    worker._backend.init.assert_not_called()
