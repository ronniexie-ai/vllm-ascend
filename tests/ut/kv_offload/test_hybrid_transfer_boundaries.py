# SPDX-License-Identifier: Apache-2.0
"""Byte-level regressions for hybrid transfers and completion lifetimes."""

import ctypes
import itertools
import threading
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector import (
    KVCacheRecvingThread,
    KVCacheTaskTracker,
    group_concurrent_contiguous,
)


def make_receiver(block_len=16, stride=32, stateful=False):
    # The guards and padding are deliberately different from source bytes.
    source = np.arange(8 * stride + 32, dtype=np.uint8)
    destination = np.full(source.shape, 0xA5, dtype=np.uint8)
    receiver = KVCacheRecvingThread.__new__(KVCacheRecvingThread)
    receiver.hma_group_size = 1
    receiver.kv_cache_specs = [MagicMock(spec=MambaSpec) if stateful else object()]
    receiver.local_engine_id = "decode"
    receiver.local_handshake_port = 1
    receiver.remote_metadata_lock = threading.Lock()
    receiver.kv_caches_base_addr = {
        "decode": {1: [destination.ctypes.data + 16]},
        "prefill": {2: [source.ctypes.data + 16]},
    }
    receiver.remote_te_port = {"prefill": {2: 3}}
    receiver._prefill_pp_size = 1
    receiver.tp_rank = 0
    receiver.block_len_per_addr = [block_len]
    receiver.block_stride_per_addr = [stride]
    receiver.addr_group_idx = [[0]]

    def copy(_session, local, remote, lengths):
        for dst, src, length in zip(local, remote, lengths, strict=True):
            ctypes.memmove(dst, src, length)
        return 0

    receiver.engine = SimpleNamespace(batch_transfer_sync_read=MagicMock(side_effect=copy))
    return receiver, source, destination


def metadata(src, dst):
    return dict(
        remote_request_id="预填充-🧪",
        remote_block_ids=(src,),
        local_block_ids=(dst,),
        remote_engine_id="prefill",
        remote_host="unused",
        remote_handshake_port=2,
    )


@pytest.mark.parametrize("block_len,stride", [(1, 1), (4, 4), (4, 16), (16, 32), (31, 32), (32, 32)])
@pytest.mark.parametrize(
    "src,dst", [([0], [7]), ([0, 1, 2], [3, 4, 5]), ([0, 2, 3], [5, 1, 2]), ([3, 2, 1], [1, 4, 7]), ([1, 1], [0, 7])]
)
def test_transfer_copies_each_payload_and_preserves_all_other_bytes(block_len, stride, src, dst):
    receiver, source, actual = make_receiver(block_len, stride)
    expected = actual.copy()
    for remote, local in zip(src, dst, strict=True):
        expected[16 + local * stride : 16 + local * stride + block_len] = source[
            16 + remote * stride : 16 + remote * stride + block_len
        ]
    receiver._transfer_kv_cache_all_groups(metadata(src, dst))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("text", ["中文边界测试", "😀🚀🧪", "e\u0301与é", "العربية日本語", "a\x00b\n\ufffd"])
@pytest.mark.parametrize("stride", [4, 8])
def test_utf8_payload_survives_multibyte_splits_across_pages(text, stride):
    payload = text.encode("utf-8")
    receiver, source, destination = make_receiver(4, stride)
    count = (len(payload) + 3) // 4
    assert count <= 8
    padded = payload.ljust(count * 4, b"\x00")
    for index in range(count):
        source[16 + index * stride : 20 + index * stride] = list(padded[index * 4 : index * 4 + 4])
    receiver._transfer_kv_cache_all_groups(metadata(list(range(count)), list(range(count))))
    restored = b"".join(destination[16 + i * stride : 20 + i * stride].tobytes() for i in range(count))
    assert restored[: len(payload)] == payload
    assert restored[: len(payload)].decode("utf-8", errors="strict") == text


@pytest.mark.parametrize("stateful", [False, True])
@pytest.mark.parametrize("src,dst", [([], [0]), ([1], [0, 1])])
def test_short_remote_group_fails_before_any_write(stateful, src, dst):
    receiver, _, destination = make_receiver(stateful=stateful)
    before = destination.copy()
    with pytest.raises(ValueError, match="cannot fill"):
        receiver._transfer_kv_cache_all_groups(metadata(src, dst))
    receiver.engine.batch_transfer_sync_read.assert_not_called()
    np.testing.assert_array_equal(destination, before)


def test_dense_suffix_transfer_uses_last_remote_blocks():
    receiver, source, destination = make_receiver(16, 16)
    expected = destination.copy()
    expected[16:48] = source[16 + 3 * 16 : 16 + 5 * 16]
    receiver._transfer_kv_cache_all_groups(metadata([1, 2, 3, 4], [0, 1]))
    np.testing.assert_array_equal(destination, expected)


def test_stateful_group_must_not_silently_truncate_remote_state():
    receiver, _, _ = make_receiver(stateful=True)
    with pytest.raises(ValueError, match="cannot fill"):
        receiver._transfer_kv_cache_all_groups(metadata([1, 2], [0]))
    receiver.engine.batch_transfer_sync_read.assert_not_called()


@pytest.mark.parametrize(
    "src,dst,expected",
    [
        ([], [], ([], [])),
        ([0], [0], ([[0]], [[0]])),
        ([1, 2, 4], [3, 4, 5], ([[1, 2], [4]], [[3, 4], [5]])),
        ([1, 1], [2, 3], ([[1], [1]], [[2], [3]])),
    ],
)
def test_grouping_preserves_mapping(src, dst, expected):
    assert group_concurrent_contiguous(src, dst) == expected


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
@pytest.mark.parametrize("failed_index", [None, 0, 2])
def test_completion_waits_for_every_peer_in_any_order(order, failed_index):
    receiver = KVCacheRecvingThread.__new__(KVCacheRecvingThread)
    receiver.request_task_counts = defaultdict(int)
    receiver.finished_request_markers = set()
    receiver.request_task_counts_lock = threading.Lock()
    tracker = KVCacheTaskTracker()
    request_id = "请求-🧪"
    tracker.add_req_to_process(request_id)
    for index in range(3):
        receiver._mark_request_task_submitted(dict(request_id=request_id, all_task_done=index == 2))
    for completed, index in enumerate(order, 1):
        if index == failed_index:
            tracker.mark_failed(request_id)
        done = receiver._mark_request_task_done(request_id, index == 2)
        assert done == (completed == 3)
        if done:
            tracker.update_done_task_count(request_id)
        expected = ({request_id}, {request_id} if failed_index is not None else set()) if done else (set(), set())
        assert tracker.get_and_clear_finished_requests_with_errors() == expected
    assert tracker.get_and_clear_finished_requests_with_errors() == (set(), set())
    assert not receiver.request_task_counts
    assert not receiver.finished_request_markers
    assert not tracker.reqs_to_process


def test_unicode_request_ids_do_not_merge_or_leak_failure():
    tracker = KVCacheTaskTracker()
    ids = ["中文", "😀", "é", "e\u0301", "a\x00b", "\ufffd", ""]
    for request_id in ids:
        tracker.add_req_to_process(request_id)
    tracker.mark_failed("é")
    tracker.update_done_task_count("e\u0301")
    assert tracker.get_and_clear_finished_requests_with_errors() == ({"e\u0301"}, set())
    for request_id in ids:
        if request_id != "e\u0301":
            tracker.update_done_task_count(request_id)
    assert tracker.get_and_clear_finished_requests_with_errors() == (set(ids) - {"e\u0301"}, {"é"})
    assert not tracker.reqs_to_process
    assert not tracker.failed_requests


@pytest.mark.parametrize("local,remote", [(([1], [2]), ([1],)), (([1],), ()), (([1],), ([1], [2]))])
def test_group_count_mismatch_fails_before_transfer(local, remote):
    receiver, _, _ = make_receiver()
    meta = metadata([], [])
    meta.update(local_block_ids=local, remote_block_ids=remote)
    with pytest.raises(ValueError, match="group counts"):
        receiver._transfer_kv_cache_all_groups(meta)
    receiver.engine.batch_transfer_sync_read.assert_not_called()


def test_missing_peer_metadata_is_loaded_before_copy():
    receiver, source, destination = make_receiver(16, 16)
    remote_addresses = receiver.kv_caches_base_addr.pop("prefill")

    def fetch(host, port):
        assert (host, port) == ("unused", 2)
        receiver.kv_caches_base_addr["prefill"] = remote_addresses

    receiver._get_remote_metadata = MagicMock(side_effect=fetch)
    expected = destination.copy()
    expected[16:32] = source[32:48]
    receiver._transfer_kv_cache_all_groups(metadata([1], [0]))
    receiver._get_remote_metadata.assert_called_once_with("unused", 2)
    np.testing.assert_array_equal(destination, expected)


@pytest.mark.parametrize("stage", [0, 1])
@pytest.mark.parametrize("with_group_map", [False, True])
def test_pipeline_stage_transfer_only_writes_its_own_destination(stage, with_group_map):
    receiver, source, first = make_receiver(16, 16)
    second = np.full_like(first, 0x5A)
    buffers = [first, second]
    expected = [buffer.copy() for buffer in buffers]
    receiver._prefill_pp_size = 2
    receiver.kv_cache_config = SimpleNamespace(kv_cache_tensors=[object(), object()])
    receiver.kv_caches_base_addr["decode"][1] = [buffer.ctypes.data + 16 for buffer in buffers]
    receiver.block_len_per_addr = [16, 16]
    receiver.block_stride_per_addr = [16, 16]
    receiver.addr_group_idx = [[0], [0]] if with_group_map else []
    meta = metadata([1, 2], [3, 4])
    meta.update(offset=stage, tp_num_need_pulls=1)
    receiver._transfer_kv_cache_all_groups(meta)
    expected[stage][64:96] = source[32:64]
    for actual, wanted in zip(buffers, expected, strict=True):
        np.testing.assert_array_equal(actual, wanted)


@pytest.mark.parametrize("num_groups,num_addresses,message", [(2, 3, "non-uniform"), (3, 3, "group-aligned")])
def test_invalid_pipeline_split_is_rejected_before_dma(num_groups, num_addresses, message):
    receiver, _, _ = make_receiver()
    receiver._prefill_pp_size = 2
    receiver.kv_cache_config = SimpleNamespace(kv_cache_tensors=[object()] * num_groups)
    receiver.kv_caches_base_addr["decode"][1] *= num_addresses
    meta = metadata([1], [2])
    meta.update(offset=0, tp_num_need_pulls=1)
    with pytest.raises(ValueError, match=message):
        receiver._transfer_kv_cache_all_groups(meta)
    receiver.engine.batch_transfer_sync_read.assert_not_called()


@pytest.mark.parametrize("final_marker", [False, True])
def test_legacy_unregistered_task_uses_explicit_final_marker(final_marker):
    receiver = KVCacheRecvingThread.__new__(KVCacheRecvingThread)
    receiver.request_task_counts = defaultdict(int)
    receiver.finished_request_markers = set()
    receiver.request_task_counts_lock = threading.Lock()
    assert receiver._mark_request_task_done("legacy", final_marker) is final_marker
    assert not receiver.request_task_counts


def test_cached_group_is_untouched_while_missing_group_is_transferred():
    receiver, source, destination = make_receiver(16, 16)
    receiver.hma_group_size = 2
    receiver.kv_cache_specs = [object(), object()]
    receiver.addr_group_idx = [[1]]
    meta = metadata([], [])
    meta.update(local_block_ids=([], [1]), remote_block_ids=([0, 1], [3]))
    expected = destination.copy()
    expected[32:48] = source[64:80]
    receiver._transfer_kv_cache_all_groups(meta)
    np.testing.assert_array_equal(destination, expected)
    receiver.engine.batch_transfer_sync_read.assert_called_once_with(
        "unused:3", [destination.ctypes.data + 32], [source.ctypes.data + 64], [16]
    )
