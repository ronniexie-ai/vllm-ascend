# SPDX-License-Identifier: Apache-2.0
"""A cache hit must never cross the first differing token or bypass guards."""

from unittest.mock import patch

import pytest

from tests.ut.patch.platform.test_connector_prefix_hit import _make_manager, _make_request

PATCH = "vllm_ascend.patch.platform.patch_connector_prefix_hit"


@pytest.mark.parametrize("position", [0, 3, 4, 63, 64, 65, 127, 128, 191, 192, 249])
@pytest.mark.parametrize("text", ["中文边界😀", "e\u0301éالعربية"])
def test_changed_utf8_token_cannot_reuse_stale_prefix(position, text):
    manager = _make_manager()
    # Byte tokens intentionally put multibyte code points across hash boundaries.
    payload = list(text.encode("utf-8"))
    tokens = (payload * (251 // len(payload) + 1))[:250]
    previous = _make_request("previous", tokens)
    manager.allocate_slots(previous, 0, num_external_computed_tokens=249, delay_cache_blocks=True)
    previous.num_computed_tokens = 249
    manager.cache_blocks(previous, 249)
    manager.free(previous)
    changed = tokens + [7]
    changed[position] ^= 1
    request = _make_request("请求😀", changed)
    request.kv_transfer_params = {"do_remote_prefill": True}
    blocks, local, shared, diverged = manager.get_computed_blocks_for_connector(request)
    assert local == min(position // 64 * 64, 192)
    assert shared == 0
    assert len(blocks.blocks[0]) == local // 64
    assert diverged == (local > 0)


@pytest.mark.parametrize("params", [None, {}, {"do_remote_prefill": False}, {"do_remote_decode": True}])
def test_nonconsumer_requests_delegate_to_original_lookup(params):
    manager = _make_manager()
    request = _make_request("request", range(250))
    request.kv_transfer_params = params
    expected = (manager.empty_kv_cache_blocks, 0, 0, False)
    with patch(PATCH + "._orig_get_computed_blocks_for_connector", return_value=expected) as original:
        assert manager.get_computed_blocks_for_connector(request) == expected
    original.assert_called_once_with(manager, request)


def test_disabled_prefix_lookup_never_queries_cache():
    manager = _make_manager()
    request = _make_request("request", range(250))
    request.kv_transfer_params = {"do_remote_prefill": True}
    with (
        patch.object(manager, "prefix_cache_lookup_enabled", return_value=False),
        patch.object(manager.coordinator, "find_longest_cache_hit_per_group") as lookup,
    ):
        assert manager.get_computed_blocks_for_connector(request) == (manager.empty_kv_cache_blocks, 0, 0, False)
    lookup.assert_not_called()


@pytest.mark.parametrize("hits", [(192, 64), (0, 0), (249, 0), (256, 0)])
def test_partial_window_zero_and_full_dense_hits_keep_original_guard(hits):
    manager = _make_manager()
    request = _make_request("request", range(250))
    request.kv_transfer_params = {"do_remote_prefill": True}
    expected = (manager.empty_kv_cache_blocks, 0, 0, False)
    with (
        patch.object(manager.coordinator, "find_longest_cache_hit_per_group", return_value=(([], []), hits)),
        patch(PATCH + "._orig_get_computed_blocks_for_connector", return_value=expected) as original,
    ):
        assert manager.get_computed_blocks_for_connector(request) == expected
    original.assert_called_once_with(manager, request)


def test_window_hit_beyond_dense_hit_uses_reconciled_boundary():
    manager = _make_manager()
    request = _make_request("request", range(250))
    request.kv_transfer_params = {"do_remote_prefill": True}
    expected = (manager.empty_kv_cache_blocks, 64, 0)
    with (
        patch.object(manager.coordinator, "find_longest_cache_hit_per_group", return_value=(([], []), (64, 128))),
        patch.object(manager, "get_computed_blocks", return_value=expected) as reconciled,
    ):
        assert manager.get_computed_blocks_for_connector(request) == (*expected, False)
    reconciled.assert_called_once_with(request)


def test_layout_without_full_attention_keeps_original_lookup():
    manager = _make_manager()
    manager.coordinator.full_attention_group_id = None
    request = _make_request("request", range(250))
    request.kv_transfer_params = {"do_remote_prefill": True}
    expected = (manager.empty_kv_cache_blocks, 0, 0, False)
    with patch(PATCH + "._orig_get_computed_blocks_for_connector", return_value=expected) as original:
        assert manager.get_computed_blocks_for_connector(request) == expected
    original.assert_called_once_with(manager, request)
