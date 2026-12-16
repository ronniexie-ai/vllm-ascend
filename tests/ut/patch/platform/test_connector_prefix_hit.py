# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Decode-side prefix reuse for windowed hybrid models (PD disaggregation)."""

from types import SimpleNamespace

import pytest
import torch
import vllm.v1.core.kv_cache_manager as kv_cache_manager
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)

import vllm_ascend.patch.platform.patch_connector_prefix_hit  # noqa: F401  (applies the patch)
from vllm_ascend.patch.platform.patch_connector_prefix_hit import _divergence_is_windowed
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import get_kv_cache_coordinator

ALIGNMENT = 64
SWA_BLOCK = 4
WINDOW = 8


def _make_manager(has_mamba: bool = False, num_blocks: int = 4000):
    kv_cache_manager.get_kv_cache_coordinator = get_kv_cache_coordinator
    init_none_hash(sha256)
    groups = [
        KVCacheGroupSpec(
            ["full"], FullAttentionSpec(block_size=ALIGNMENT, num_kv_heads=1, head_size=1, dtype=torch.float32)
        ),
        KVCacheGroupSpec(
            ["swa"],
            SlidingWindowSpec(
                block_size=SWA_BLOCK,
                num_kv_heads=1,
                head_size=2,
                dtype=torch.float32,
                sliding_window=WINDOW,
            ),
            is_eagle_group=True,
        ),
    ]
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=0,
    )
    object.__setattr__(
        config,
        "kv_transfer_config",
        SimpleNamespace(
            is_kv_producer=False,
            is_kv_consumer=True,
            kv_connector="MooncakeHybridConnector",
            kv_connector_extra_config={},
        ),
    )
    return kv_cache_manager.KVCacheManager(
        config,
        max_model_len=1000,
        scheduler_block_size=ALIGNMENT,
        hash_block_size=SWA_BLOCK,
        enable_caching=True,
        use_eagle=True,
        num_prefill_lookahead=1,
    )


def _make_request(request_id, tokens):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request

    return Request(
        request_id=request_id,
        prompt_token_ids=list(tokens),
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        block_hasher=get_request_block_hasher(SWA_BLOCK, sha256),
    )


def test_decoder_reuses_prefix_its_windowed_groups_cannot_match():
    """The full-attention hit is the resumable prefix; the windowed groups only
    need their own tail, which the connector transfers anyway."""

    manager = _make_manager()
    tokens = list(range(250))

    imported = _make_request("d0", tokens)
    manager.allocate_slots(
        imported,
        1,
        num_external_computed_tokens=len(tokens) - 1,
        delay_cache_blocks=True,
        full_sequence_must_fit=True,
    )
    imported.num_computed_tokens = len(tokens) - 1
    manager.cache_blocks(imported, len(tokens) - 1)
    manager.free(imported)

    sibling = _make_request("d1", tokens + [7])
    sibling.kv_transfer_params = {"do_remote_prefill": True}
    blocks, local, shared, diverged = manager.get_computed_blocks_for_connector(sibling)

    # Full attention resumes at the last aligned boundary; the windowed group
    # is empty, so the hit is flagged as diverged.
    assert local == 192
    assert diverged is True
    assert shared == 0
    assert len(blocks.blocks[0]) > 0
    assert len(blocks.blocks[1]) == 0

    # Only the suffix is left for the connector to pull.
    num_external = sibling.num_tokens - 1 - local
    assert num_external == 58

    allocated = manager.allocate_slots(
        sibling,
        1,
        num_new_computed_tokens=local,
        new_computed_blocks=blocks,
        num_external_computed_tokens=num_external,
        delay_cache_blocks=True,
        full_sequence_must_fit=True,
    )
    assert allocated is not None
    windowed = manager.get_blocks("d1").blocks[1]
    live_windowed = [block for block in windowed if not block.is_null]
    # The windowed group keeps exactly its attention tail, which already
    # covers the 8-token window.
    assert len(live_windowed) * SWA_BLOCK >= WINDOW


def test_divergence_with_a_stateful_group_is_not_reused():
    coordinator = SimpleNamespace(
        full_attention_group_id=0,
        single_type_managers=(
            object(),  # full attention stand-in
            SlidingWindowManager.__new__(SlidingWindowManager),
        ),
    )
    # A windowed laggard is fine...
    assert _divergence_is_windowed(coordinator, (192, 0)) is True
    # A partial window hit is not necessarily a suffix of the remote tail.
    assert _divergence_is_windowed(coordinator, (192, 64)) is False

    # ...but a stateful one (Mamba) must keep the upstream reconciled path.
    stateful = SimpleNamespace(
        full_attention_group_id=0,
        single_type_managers=(
            object(),
            MambaManager.__new__(MambaManager),
        ),
    )
    assert _divergence_is_windowed(stateful, (192, 0)) is False


def test_request_without_a_remote_prefill_keeps_upstream_behaviour():
    """A prefiller must not adopt the dense-only hit: it would compute from the
    boundary without the windowed groups' history."""

    manager = _make_manager()
    tokens = list(range(250))
    imported = _make_request("d0", tokens)
    manager.allocate_slots(
        imported,
        1,
        num_external_computed_tokens=len(tokens) - 1,
        delay_cache_blocks=True,
        full_sequence_must_fit=True,
    )
    imported.num_computed_tokens = len(tokens) - 1
    manager.cache_blocks(imported, len(tokens) - 1)
    manager.free(imported)

    local_request = _make_request("d1", tokens + [7])
    local_request.kv_transfer_params = {"do_remote_decode": True}
    _, local, _, diverged = manager.get_computed_blocks_for_connector(local_request)
    assert local == 0
    assert diverged is False


@pytest.mark.parametrize("prompt_len", [65, 127, 128, 129, 191, 192, 193, 249, 250, 251, 255, 256, 257, 511])
def test_incremental_transfer_matches_full_transfer(prompt_len):
    """Exercise actual allocation, metadata and copy ranges against CPU KV buffers."""
    import ctypes
    import threading
    from unittest.mock import MagicMock

    import numpy as np

    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector import (
        KVCacheRecvingThread,
        MooncakeConnectorScheduler,
    )

    block_sizes = [ALIGNMENT, SWA_BLOCK]
    tokens = list(range(prompt_len)) + [7]

    def make_buffers():
        return [np.full((4000, size), -1, dtype=np.float32) for size in block_sizes]

    def fill_prompt(manager, request, buffers):
        for gid, group in enumerate(manager.get_blocks(request.request_id).blocks):
            for pos, block in enumerate(group):
                if not block.is_null:
                    buffers[gid][block.block_id] = gid * 10000 + np.arange(
                        pos * block_sizes[gid], (pos + 1) * block_sizes[gid]
                    )

    producer = _make_manager()
    prefill = _make_request("prefill", tokens)
    producer.allocate_slots(prefill, 0, num_external_computed_tokens=prompt_len, delay_cache_blocks=True)
    source_buffers = make_buffers()
    fill_prompt(producer, prefill, source_buffers)
    scheduler = MooncakeConnectorScheduler.__new__(MooncakeConnectorScheduler)
    scheduler.use_hybrid = True
    scheduler.need_truncate = True
    scheduler.group_block_size = block_sizes
    scheduler.num_swa_blocks = [0, 3]
    scheduler.kv_cache_specs = []
    remote_blocks = scheduler.get_sw_clipped_blocks(
        scheduler._compute_transfer_block_ids(producer.get_block_ids("prefill"), prompt_len)
    )
    values = []
    transfer_bytes = []
    for warm in (False, True):
        manager = _make_manager()
        destination_buffers = make_buffers()
        if warm:
            previous = _make_request("previous", tokens[:-1])
            manager.allocate_slots(previous, 0, num_external_computed_tokens=prompt_len - 1, delay_cache_blocks=True)
            fill_prompt(manager, previous, destination_buffers)
            previous.num_computed_tokens = prompt_len - 1
            manager.cache_blocks(previous, prompt_len - 1)
            manager.free(previous)
        request = _make_request("decode", tokens)
        request.kv_transfer_params = dict(
            do_remote_prefill=True,
            remote_block_ids=remote_blocks,
            remote_engine_id="prefill",
            remote_host="unused",
            remote_port=2,
            remote_request_id="prefill",
        )
        blocks, local_hit, _, _ = manager.get_computed_blocks_for_connector(request)
        external, asynchronous = scheduler.get_num_new_matched_tokens(request, local_hit)
        assert asynchronous and external > 0
        manager.allocate_slots(
            request,
            0,
            num_new_computed_tokens=local_hit,
            new_computed_blocks=blocks,
            num_external_computed_tokens=external,
            delay_cache_blocks=True,
        )
        scheduler._reqs_need_recv = {}
        scheduler._reqs_need_send = {}
        scheduler._reqs_in_batch = set()
        scheduler.update_state_after_alloc(request, manager.get_blocks("decode"), external)
        meta = scheduler.build_connector_meta(MagicMock()).requests["decode"]
        receiver = KVCacheRecvingThread.__new__(KVCacheRecvingThread)
        receiver.hma_group_size = 2
        receiver.kv_cache_specs = [group.kv_cache_spec for group in manager.kv_cache_config.kv_cache_groups]
        receiver.local_engine_id = "decode"
        receiver.local_handshake_port = 1
        receiver.remote_metadata_lock = threading.Lock()
        receiver.kv_caches_base_addr = {
            "decode": {1: [buf.ctypes.data for buf in destination_buffers]},
            "prefill": {2: [buf.ctypes.data for buf in source_buffers]},
        }
        receiver.remote_te_port = {"prefill": {2: 3}}
        receiver.block_len_per_addr = [buf.strides[0] for buf in source_buffers]
        receiver.block_stride_per_addr = receiver.block_len_per_addr
        receiver.addr_group_idx = [[0], [1]]
        receiver._prefill_pp_size = 1
        receiver.tp_rank = 0
        copied = []

        def read(_session, local_addresses, remote_addresses, lengths, copied=copied):
            for dst, src, length in zip(local_addresses, remote_addresses, lengths, strict=True):
                ctypes.memmove(dst, src, length)
            copied.extend(lengths)
            return 0

        receiver.engine = SimpleNamespace(batch_transfer_sync_read=read)
        receiver._transfer_kv_cache_all_groups(
            dict(
                remote_request_id="prefill",
                remote_block_ids=meta.remote_block_ids,
                local_block_ids=meta.local_block_ids,
                remote_engine_id="prefill",
                remote_host="unused",
                remote_handshake_port=2,
            )
        )
        actual = []
        for gid, group in enumerate(manager.get_blocks("decode").blocks):
            for pos, block in enumerate(group):
                if block.is_null:
                    continue
                count = min(block_sizes[gid], prompt_len - pos * block_sizes[gid])
                expected = gid * 10000 + np.arange(pos * block_sizes[gid], pos * block_sizes[gid] + count)
                np.testing.assert_array_equal(destination_buffers[gid][block.block_id, :count], expected)
                actual.extend(destination_buffers[gid][block.block_id, :count].tolist())
        values.append(actual)
        transfer_bytes.append(sum(copied))
    assert values[0] == values[1]
    assert transfer_bytes[1] <= transfer_bytes[0]
    if prompt_len == 250:
        assert transfer_bytes[1] < transfer_bytes[0]


def test_other_connectors_keep_reconciled_lookup():
    manager = _make_manager()
    manager.kv_cache_config.kv_transfer_config.kv_connector = "NixlConnector"
    request = _make_request("other", list(range(250)))
    request.kv_transfer_params = {"do_remote_prefill": True}
    from unittest.mock import patch

    expected = (manager.empty_kv_cache_blocks, 0, 0, False)
    with patch(
        "vllm_ascend.patch.platform.patch_connector_prefix_hit._orig_get_computed_blocks_for_connector",
        return_value=expected,
    ) as original:
        assert manager.get_computed_blocks_for_connector(request) == expected
        original.assert_called_once_with(manager, request)
