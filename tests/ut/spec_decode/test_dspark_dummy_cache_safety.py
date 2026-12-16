# SPDX-License-Identifier: Apache-2.0
"""Dummy runs must invalidate every slot alias before any cache writer runs."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.spec_decode import dspark_proposer as module


@pytest.mark.parametrize("size", [0, 1, 32])
@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
@pytest.mark.parametrize("forward_fails", [False, True])
def test_dummy_cannot_overwrite_previous_request_cache(monkeypatch, size, profile, graph_mode, forward_fails):
    proposer = module.AscendDSparkProposer.__new__(module.AscendDSparkProposer)
    proposer.num_query_per_req = 1
    proposer.max_query_tokens = 32
    proposer.num_speculative_tokens = 1
    proposer.runner = SimpleNamespace(
        _sync_metadata_across_dp=lambda num_tokens, **kwargs: (size, None, None), dynamic_eplb=False
    )
    proposer.use_cuda_graph = graph_mode == CUDAGraphMode.FULL
    proposer._context_positions_buffer = torch.arange(32)
    proposer.hidden_states = torch.zeros(32, 4)
    proposer.input_ids = torch.zeros(32, dtype=torch.int64)
    proposer.token_indices_to_sample = torch.ones(32, dtype=torch.int32)
    proposer._get_positions = lambda count: proposer._context_positions_buffer[:count]
    proposer.vllm_config = SimpleNamespace()
    proposer._per_group_query_slot_mapping_buffers = {gid: torch.arange(size) for gid in [0, 3]}
    proposer._per_group_context_slot_mapping_buffers = {gid: torch.arange(size) for gid in [0, 3]}
    # These are the aliases held by layers and graph input construction.
    proposer._context_slot_mapping_buffers = [
        proposer._per_group_context_slot_mapping_buffers[0][:],
        proposer._per_group_context_slot_mapping_buffers[3][:],
        proposer._per_group_context_slot_mapping_buffers[0][:],
    ]
    aliases = proposer._context_slot_mapping_buffers
    pointers = [slots.data_ptr() for slots in aliases]
    cache = torch.arange(64, dtype=torch.int64)
    saved = cache.clone()
    writes = []

    def cache_writer(*args, **kwargs):
        slots = list(proposer._per_group_query_slot_mapping_buffers.values()) + aliases
        for mapping in slots:
            assert torch.all(mapping == -1)
            valid = mapping[mapping >= 0].long()
            cache[valid] = 999
        writes.append(1)
        if forward_fails:
            raise RuntimeError("draft forward failed")

    proposer.model = MagicMock(side_effect=cache_writer)
    proposer.model.precompute_and_store_context_kv.side_effect = cache_writer
    proposer._runnable = MagicMock(side_effect=cache_writer)
    monkeypatch.setattr(module, "set_ascend_forward_context", lambda *args, **kwargs: nullcontext())
    if forward_fails:
        with pytest.raises(RuntimeError, match="draft forward failed"):
            proposer.dummy_run(size, num_reqs=int(size > 0), is_profile=profile, aclgraph_runtime_mode=graph_mode)
    else:
        proposer.dummy_run(size, num_reqs=int(size > 0), is_profile=profile, aclgraph_runtime_mode=graph_mode)
    assert writes
    assert torch.equal(cache, saved)
    assert proposer._context_slot_mapping_buffers is aliases
    assert [slots.data_ptr() for slots in aliases] == pointers
    assert all(torch.all(slots == -1) for slots in aliases)
