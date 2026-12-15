# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reuse dense prefixes with Mooncake while transferring missing window tails.

Only zero-hit sliding-window groups may lag the dense prefix. Their entire
live window is allocated as uncached blocks and transferred, independently
of the dense suffix length. Partial window hits and stateful groups retain
the reconciled lookup because the connector's suffix mapping cannot express
arbitrary holes. This requires Mooncake's validated per-group transfers and
failure-aware completion; other connectors retain their original behavior.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

if TYPE_CHECKING:
    from vllm.v1.request import Request

_orig_get_computed_blocks_for_connector = KVCacheManager.get_computed_blocks_for_connector


def _divergence_is_windowed(coordinator: HybridKVCacheCoordinator, per_group_hits: tuple[int, ...]) -> bool:
    """Whether every group lagging behind full attention is a windowed one."""
    full_group_id = coordinator.full_attention_group_id
    assert full_group_id is not None
    full_hit = per_group_hits[full_group_id]
    for group_id, hit in enumerate(per_group_hits):
        if hit >= full_hit:
            continue
        if hit != 0 or not isinstance(coordinator.single_type_managers[group_id], SlidingWindowManager):
            return False
    return True


def get_computed_blocks_for_connector(self, request: Request):
    params = getattr(request, "kv_transfer_params", None) or {}
    transfer_config = getattr(self.kv_cache_config, "kv_transfer_config", None)
    if (
        not params.get("do_remote_prefill")
        or getattr(transfer_config, "kv_connector", None) != "MooncakeHybridConnector"
    ):
        # Only a decode node resumes a transferred prefix. A prefiller reuses
        # nothing here: it would have to compute from the boundary without the
        # windowed groups' history and produce wrong attention.
        return _orig_get_computed_blocks_for_connector(self, request)
    coordinator = self.coordinator
    if (
        not self.kv_cache_config.has_mamba_layers
        and isinstance(coordinator, HybridKVCacheCoordinator)
        and coordinator.full_attention_group_id is not None
    ):
        if not self.prefix_cache_lookup_enabled(request):
            return self.empty_kv_cache_blocks, 0, 0, False
        full_group_id = coordinator.full_attention_group_id
        computed, per_group_hits = coordinator.find_longest_cache_hit_per_group(
            request.block_hashes, request.num_tokens - 1
        )
        if any(hit > per_group_hits[full_group_id] for hit in per_group_hits):
            # A lagging group reached deeper than full attention: its dense
            # blocks are gone, so only the reconciled boundary is trustworthy.
            return *self.get_computed_blocks(request), False
        full_hit = per_group_hits[full_group_id]
        if full_hit >= request.num_tokens - 1:
            # Keep a real remote load to supply the missing window. A dense
            # full hit alone must never turn into a zero-byte window transfer.
            return _orig_get_computed_blocks_for_connector(self, request)
        if full_hit > 0 and per_group_hits and _divergence_is_windowed(coordinator, per_group_hits):
            return (
                self.create_kv_cache_blocks(computed),
                full_hit,
                0,
                min(per_group_hits) < full_hit,
            )
    return _orig_get_computed_blocks_for_connector(self, request)


KVCacheManager.get_computed_blocks_for_connector = get_computed_blocks_for_connector
