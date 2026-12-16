# SPDX-License-Identifier: Apache-2.0
"""Sparse retention must never advertise an unavailable window checkpoint."""

import hashlib
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, SlidingWindowSpec

from vllm_ascend.patch.platform.patch_kv_cache_coordinator import AscendHybridKVCacheCoordinator


def make_coordinator(interval):
    register_all_kvcache_specs(None)
    specs = [
        FullAttentionSpec(block_size=64, num_kv_heads=1, head_size=8, dtype=torch.bfloat16),
        SlidingWindowSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.bfloat16, sliding_window=8),
    ]
    config = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([str(i)], spec) for i, spec in enumerate(specs)],
        prefix_cache_retention_interval=interval,
    )
    return AscendHybridKVCacheCoordinator(
        config,
        max_model_len=1024,
        use_eagle=False,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        pcp_world_size=1,
        hash_block_size=4,
        scheduler_block_size=64,
        max_in_flight_tokens=256,
    )


def cache_request(coordinator, request_id, hashes, incremental=False):
    request = SimpleNamespace(
        request_id=request_id, block_hashes=hashes, num_prompt_tokens=257, shared_prefix_boundary=None
    )
    for tokens in [64, 128, 192, 256] if incremental else [256]:
        for manager in coordinator.single_type_managers:
            manager.allocate_new_blocks(request_id, tokens, tokens)
        coordinator.cache_blocks(request, tokens)
    coordinator.free(request_id)


def prompt_hashes(text):
    # Chain hashes so a different prefix also changes every suffix hash.
    digest = text.encode("utf-8")
    result = []
    for index in range(64):
        digest = hashlib.sha256(digest + bytes([index])).digest()
        result.append(digest)
    return result


@pytest.mark.parametrize("interval", [None, 0, 64, 128, 256, 512])
@pytest.mark.parametrize("incremental", [False, True])
def test_retention_hits_respect_every_alignment_boundary(interval, incremental, monkeypatch):
    monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "192")
    coordinator = make_coordinator(interval)
    assert coordinator.retention_interval == interval
    assert coordinator.group_block_sizes == (64, 4)
    hashes = prompt_hashes("中文😀e\u0301")
    free_before = coordinator.block_pool.get_num_free_blocks()
    cache_request(coordinator, "请求-😀", hashes, incremental)
    assert coordinator.block_pool.get_num_free_blocks() == free_before
    for limit in [0, 1, 3, 4, 7, 8, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256]:
        checkpoints = [256]
        if interval is None:
            checkpoints += [64, 128, 192]
        elif interval > 0:
            checkpoints += list(range(interval, 256, interval))
        expected = max([0] + [boundary for boundary in checkpoints if boundary <= limit])
        blocks, hit, _ = coordinator.find_longest_cache_hit(hashes, limit)
        assert hit == expected, (interval, incremental, limit)
        assert len(blocks[0]) == hit // 64
    assert coordinator.find_longest_cache_hit([], 0)[1] == 0
    assert coordinator.find_longest_cache_hit(prompt_hashes("另一个请求😀"), 256)[1] == 0


@pytest.mark.parametrize("interval", [-128, -1, 1, 4, 63, 65, 127, 129])
def test_invalid_retention_interval_fails_before_allocating_cache(interval):
    with pytest.raises(ValueError, match="non-negative and a multiple"):
        make_coordinator(interval)


@pytest.mark.parametrize("interval", [None, 0, 128])
def test_repeated_unicode_requests_preserve_identity_and_release_pages(interval):
    coordinator = make_coordinator(interval)
    capacity = coordinator.block_pool.get_num_free_blocks()
    for request_id in ["é", "e\u0301", "中文", "😀", "a\x00b", "\ufffd"]:
        hashes = prompt_hashes(request_id)
        assert coordinator.find_longest_cache_hit(hashes, 256)[1] == 0
        cache_request(coordinator, request_id, hashes)
        assert coordinator.find_longest_cache_hit(hashes, 256)[1] == 256
        assert coordinator.block_pool.get_num_free_blocks() == capacity
        for manager in coordinator.single_type_managers:
            assert request_id not in manager.req_to_blocks
