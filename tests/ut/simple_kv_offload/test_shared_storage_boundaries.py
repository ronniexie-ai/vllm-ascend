# SPDX-License-Identifier: Apache-2.0
"""Offload must restore bytes, including padding and mixed-dtype aliases."""

from types import SimpleNamespace

import pytest
import torch

from tests.ut.simple_kv_offload.test_shared_storage_offload import make_worker, shared_layout


@pytest.mark.parametrize("scale_first", [False, True])
@pytest.mark.parametrize(
    "source,target",
    [([0], [3]), ([3], [0]), ([0, 1, 2, 3], [3, 2, 1, 0]), ([0, 2], [1, 3]), ([0, 1, 2, 3], [0, 1, 2, 3])],
)
def test_full_byte_patterns_restore_without_touching_adjacent_pages(monkeypatch, scale_first, source, target):
    backing, caches, config, pages = shared_layout(scale_first)
    # Include high-bit bytes, NaN bit patterns, zeros and every uint8 value.
    backing.copy_((torch.arange(backing.numel()) % 256).to(torch.uint8))
    saved = [page.clone() for page in pages]
    worker = make_worker(monkeypatch, config)
    worker.register_kv_caches(caches)
    source_ids, target_ids = torch.tensor(source), torch.tensor(target)
    cpu_ids = torch.arange(len(source))
    for name, view in worker.gpu_kv_caches.items():
        worker.cpu_kv_caches[name].index_copy_(0, cpu_ids, view.index_select(0, source_ids))
    for poison in (0, 0xFF, 0xA5):
        backing.fill_(poison)
        for name, view in worker.gpu_kv_caches.items():
            view.index_copy_(0, target_ids, worker.cpu_kv_caches[name].index_select(0, cpu_ids))
        for page, original in zip(pages, saved, strict=True):
            expected = torch.full_like(page, poison)
            expected.index_copy_(0, target_ids, original.index_select(0, source_ids))
            assert torch.equal(page, expected)
        assert torch.all(backing[:128] == poison)
        assert torch.all(backing[-64:] == poison)


@pytest.mark.parametrize("reverse_descriptors", [False, True])
@pytest.mark.parametrize("reverse_caches", [False, True])
def test_registration_order_does_not_lose_or_duplicate_physical_pages(monkeypatch, reverse_descriptors, reverse_caches):
    _, caches, config, expected = shared_layout(scale_first=True)
    if reverse_descriptors:
        config.kv_cache_tensors.reverse()
    if reverse_caches:
        caches = dict(reversed(list(caches.items())))
    worker = make_worker(monkeypatch, config)
    worker.register_kv_caches(caches)
    assert {(t.data_ptr(), tuple(t.shape)) for t in worker.gpu_kv_caches.values()} == {
        (t.data_ptr(), tuple(t.shape)) for t in expected
    }
    assert len(worker.cpu_kv_caches) == 4


@pytest.mark.parametrize("extra_bytes", [0, 1, 127])
def test_last_page_may_end_exactly_at_storage_boundary(monkeypatch, extra_bytes):
    num_blocks, page_size = 4, 16
    storage = torch.arange(num_blocks * page_size + extra_bytes, dtype=torch.uint8)
    tensor = storage.as_strided((num_blocks, 8), (page_size, 1))
    descriptor = SimpleNamespace(layers=["层😀"], layer_stride=64, block_stride=page_size, offset=0)
    config = SimpleNamespace(num_blocks=num_blocks, kv_cache_tensors=[descriptor])
    worker = make_worker(monkeypatch, config)
    worker.register_kv_caches({"层😀": tensor})
    view = next(iter(worker.gpu_kv_caches.values()))
    assert view.shape == (num_blocks, page_size)
    assert torch.equal(view.view(torch.uint8).flatten(), storage[: num_blocks * page_size])


@pytest.mark.parametrize("missing_bytes", [1, 7, 8])
def test_partial_last_page_is_rejected_even_when_logical_tensor_fits(monkeypatch, missing_bytes):
    num_blocks, page_size = 4, 16
    storage = torch.zeros(num_blocks * page_size - missing_bytes, dtype=torch.uint8)
    tensor = storage.as_strided((num_blocks, 8), (page_size, 1))
    descriptor = SimpleNamespace(layers=["layer"], layer_stride=64, block_stride=page_size, offset=0)
    worker = make_worker(monkeypatch, SimpleNamespace(num_blocks=num_blocks, kv_cache_tensors=[descriptor]))
    with pytest.raises(ValueError, match="backing allocation"):
        worker.register_kv_caches({"layer": tensor})
    worker._backend.init.assert_not_called()


@pytest.mark.parametrize("stride", [0, -1])
def test_nonpositive_page_stride_is_rejected_before_backend_init(monkeypatch, stride):
    _, caches, config, _ = shared_layout()
    config.kv_cache_tensors[0].block_stride = stride
    worker = make_worker(monkeypatch, config)
    with pytest.raises(ValueError, match="backing allocation"):
        worker.register_kv_caches(caches)
    worker._backend.init.assert_not_called()


def test_empty_registration_does_not_initialize_backend(monkeypatch):
    _, _, config, _ = shared_layout()
    worker = make_worker(monkeypatch, config)
    worker.register_kv_caches({})
    worker._backend.init.assert_not_called()


def test_duplicate_physical_page_descriptors_do_not_consume_extra_cpu_capacity(monkeypatch):
    _, caches, config, expected = shared_layout()
    config.kv_cache_tensors.append(
        SimpleNamespace(layers=["layer0.indexer"], layer_stride=0, block_stride=16, offset=0)
    )
    worker = make_worker(monkeypatch, config)
    worker.register_kv_caches(caches)
    assert len(worker.gpu_kv_caches) == len(expected) == 4
    assert worker.num_cpu_blocks == 20


def test_inconsistent_reconstructed_aliases_fail_before_backend_init(monkeypatch):
    from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple import worker as module

    _, caches, config, _ = shared_layout()
    malformed_page = SimpleNamespace(placements=(("layer0.indexer", 0), ("layer1.indexer", 0)), block_stride=16)
    monkeypatch.setattr(module, "reconstruct_shared_pages", lambda *_: [malformed_page])
    worker = make_worker(monkeypatch, config)
    with pytest.raises(ValueError, match="inconsistent backing addresses"):
        worker.register_kv_caches(caches)
    worker._backend.init.assert_not_called()
