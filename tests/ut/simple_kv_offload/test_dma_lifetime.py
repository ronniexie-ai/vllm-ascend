# SPDX-License-Identifier: Apache-2.0
"""DMA host submission, descriptor ownership and NPU event fencing."""

import gc
import threading
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple import copy_backend, npu_mem_ops
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.worker import SimpleCPUOffloadNPUWorker


class FakeEvent:
    def __init__(self, ready=False):
        self.ready = ready
        self.recorded_stream = None
        self.sync_count = 0

    def record(self, stream):
        self.recorded_stream = stream

    def query(self):
        return self.ready

    def synchronize(self):
        self.sync_count += 1
        self.ready = True


@pytest.fixture
def npu(monkeypatch):
    compute = object()
    npu = SimpleNamespace(
        Event=FakeEvent, current_stream=lambda: compute, set_device=MagicMock(), stream=lambda _: nullcontext()
    )
    monkeypatch.setattr(torch, "npu", npu)
    monkeypatch.setattr(torch.cuda, "current_stream", MagicMock(side_effect=AssertionError("CUDA stream on NPU")))
    return npu


def make_worker(backend):
    worker = SimpleCPUOffloadNPUWorker.__new__(SimpleCPUOffloadNPUWorker)
    worker._backend = backend
    worker._connector_metadata = None
    worker._store_submitted = False
    worker._store_compute_done = None
    worker._load_events = []
    worker._store_events = []
    worker._pending_load_event_indices = set()
    worker._pending_store_event_indices = set()
    worker._completed_store_events = {}
    worker._load_hwm = worker._store_hwm = -1
    return worker


@pytest.fixture
def backend(npu, monkeypatch):
    src, dst = {"kv": torch.zeros((4, 16), dtype=torch.uint8)}, {"kv": torch.zeros((4, 16), dtype=torch.uint8)}
    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", MagicMock(), raising=False)
    backend = copy_backend.NPUDmaCopyBackend()
    backend.init(src, dst, torch.device("cpu"), MagicMock(), MagicMock())
    yield backend
    backend.shutdown()
    cleanup = getattr(backend, "_thread", None)
    if cleanup is not None:
        cleanup.join(timeout=2)
        assert not cleanup.is_alive()


@pytest.mark.parametrize("is_store", [False, True])
def test_descriptors_remain_alive_until_event_completion(backend, monkeypatch, is_store):
    refs = []
    published = threading.Event()

    class PublishedEvents(list):
        def append(self, value):
            super().append(value)
            published.set()

    def swap(src, dst, sizes, direction):
        refs.extend(weakref.ref(tensor) for tensor in (src, dst, sizes))

    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", swap)
    worker = make_worker(backend)
    events = PublishedEvents()
    if is_store:
        worker._store_events = events
    else:
        worker._load_events = events
    backend.launch_copy([0], [1], is_store, 7, events)
    assert published.wait(timeout=2)
    gc.collect()
    assert all(ref() is not None for ref in refs)
    assert worker._poll_stream_events(is_store) == -1
    assert all(ref() is not None for ref in refs)
    events[0][1].ready = True
    assert worker._poll_stream_events(is_store) == 7
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_get_finished_reports_events_without_resubmitting_transfers(npu):
    backend = MagicMock()
    worker = make_worker(backend)
    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            load_event=1,
            load_cpu_blocks=[0],
            load_gpu_blocks=[1],
            store_event=2,
            store_gpu_blocks=[2],
            store_cpu_blocks=[3],
        )
    )
    worker.start_load_kv()
    worker.wait_for_save()
    worker.get_finished(set())
    worker.get_finished(set())
    worker.clear_connector_metadata()
    assert backend.launch_copy.call_count == 2
    assert [call.kwargs["is_store"] for call in backend.launch_copy.call_args_list] == [False, True]
    barrier = backend.launch_copy.call_args_list[1].kwargs["wait_event"]
    assert barrier.recorded_stream is npu.current_stream()


def test_preemption_drains_host_queue_before_synchronizing_events(npu):
    worker = make_worker(MagicMock())
    event = FakeEvent()
    worker._backend.drain_submissions.side_effect = lambda: worker._load_events.append((4, event))
    worker.handle_preemptions(SimpleCPUOffloadMetadata(need_flush=True))
    assert event.sync_count == 1
    assert worker._load_hwm == 4
    assert worker._load_events == []
    worker._backend.release_completed.assert_called_once_with(False, 4)


def test_copy_worker_failure_is_reported_even_without_pending_events(npu):
    worker = make_worker(MagicMock())
    worker._backend.check_error.side_effect = RuntimeError("copy worker failed")
    with pytest.raises(RuntimeError, match="copy worker failed"):
        worker.get_finished(set())


def test_empty_source_with_nonempty_destination_is_rejected(monkeypatch):
    src, dst = {"kv": torch.zeros((1, 4))}, {"kv": torch.zeros((1, 4))}
    params = npu_mem_ops.build_params(src, dst, npu_mem_ops.DIRECTION_H2D)
    swap = MagicMock()
    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", swap, raising=False)
    with pytest.raises(AssertionError, match="counts must match"):
        npu_mem_ops.copy_blocks([], [0], params)
    swap.assert_not_called()


def test_completion_poll_does_not_repeat_already_submitted_load(npu):
    backend = MagicMock()
    worker = make_worker(backend)
    worker.bind_connector_metadata(SimpleCPUOffloadMetadata(load_event=1, load_cpu_blocks=[0], load_gpu_blocks=[1]))
    worker.start_load_kv()
    worker.get_finished(set())
    worker.get_finished(set())
    backend.launch_copy.assert_called_once()


@pytest.mark.parametrize("is_store", [False, True])
@pytest.mark.parametrize("explicit_barrier", [False, True])
def test_copy_waits_for_compute_without_synchronizing_device(backend, npu, is_store, explicit_barrier):
    barrier = FakeEvent() if explicit_barrier else None
    events = []
    backend.launch_copy([0], [1], is_store, 1, events, wait_event=barrier)
    backend.drain_submissions()
    stream = backend._store_stream if is_store else backend._load_stream
    dependency = stream.wait_event.call_args.args[0]
    if explicit_barrier:
        assert dependency is barrier
    else:
        assert dependency.recorded_stream is npu.current_stream()
    assert len(events) == 1
    assert events[0][1].recorded_stream is stream
    assert events[0][1].sync_count == 0
    stream.synchronize.assert_not_called()


def test_load_and_store_with_same_event_number_have_independent_owners(backend):
    worker = make_worker(backend)
    backend.launch_copy([0], [1], False, 3, worker._load_events)
    backend.launch_copy([1], [2], True, 3, worker._store_events)
    backend.drain_submissions()
    assert set(backend._keep_alive) == {(False, 3), (True, 3)}
    worker._load_events[0][1].ready = True
    worker._poll_stream_events(False)
    assert set(backend._keep_alive) == {(True, 3)}
    worker._store_events[0][1].ready = True
    worker._poll_stream_events(True)
    assert backend._keep_alive == {}


def test_operator_failure_keeps_descriptors_and_propagates_error(backend, monkeypatch):
    refs = []

    def fail(src, dst, sizes, direction):
        refs.extend(weakref.ref(t) for t in (src, dst, sizes))
        raise RuntimeError("DMA submission failed")

    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", fail)
    backend.launch_copy([0], [1], False, 8, [])
    with pytest.raises(RuntimeError, match="copy worker failed") as error:
        backend.drain_submissions()
    assert "DMA submission failed" in str(error.value.__cause__)
    assert all(ref() is not None for ref in refs)
    assert (False, 8) in backend._keep_alive
    with pytest.raises(RuntimeError, match="copy worker failed"):
        backend.launch_copy([0], [1], True, 9, [])


def test_event_record_failure_does_not_release_submitted_dma(backend, npu):
    class BrokenEvent(FakeEvent):
        def record(self, stream):
            raise RuntimeError("record failed")

    npu.Event = BrokenEvent
    backend.launch_copy([0], [1], False, 4, [], wait_event=FakeEvent())
    with pytest.raises(RuntimeError, match="copy worker failed"):
        backend.drain_submissions()
    assert len(backend._keep_alive[(False, 4)]) == 3


def test_failed_copy_drains_later_host_jobs_without_submitting_them(backend, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        entered.set()
        assert release.wait(timeout=2)
        raise RuntimeError("first copy failed")

    monkeypatch.setattr(copy_backend, "copy_blocks", fail)
    try:
        backend.launch_copy([0], [1], False, 1, [])
        assert entered.wait(timeout=2)
        backend.launch_copy([1], [2], False, 2, [])
    finally:
        release.set()
    with pytest.raises(RuntimeError, match="copy worker failed"):
        backend.drain_submissions()
    assert calls == [1]
    assert backend._queue.unfinished_tasks == 0


def test_duplicate_inflight_event_cannot_overwrite_descriptor_owners(backend):
    events = []
    backend.launch_copy([0], [1], False, 2, events)
    backend.drain_submissions()
    owner = backend._keep_alive[(False, 2)]
    backend.launch_copy([1], [2], False, 2, events)
    with pytest.raises(RuntimeError, match="copy worker failed") as error:
        backend.drain_submissions()
    assert "Duplicate" in str(error.value.__cause__)
    assert backend._keep_alive[(False, 2)] is owner
    assert len(events) == 1


def test_submission_timeout_keeps_live_buffers(backend, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = copy_backend.copy_blocks

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=2)
        return original(*args, **kwargs)

    monkeypatch.setattr(copy_backend, "copy_blocks", blocked)
    backend._SUBMISSION_TIMEOUT = 0.01
    try:
        backend.launch_copy([0], [1], False, 1, [])
        assert entered.wait(timeout=2)
        with pytest.raises(TimeoutError, match="submission drain"):
            backend.drain_submissions()
        assert backend._cache_refs is not None
        assert backend._queue.unfinished_tasks == 1
    finally:
        release.set()
        backend._SUBMISSION_TIMEOUT = 2
        backend.drain_submissions()


def test_shutdown_timeout_retains_buffers_until_host_and_device_complete(backend, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = copy_backend.copy_blocks

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=2)
        return original(*args, **kwargs)

    monkeypatch.setattr(copy_backend, "copy_blocks", blocked)
    backend._SHUTDOWN_TIMEOUT = 0.01
    try:
        backend.launch_copy([0], [1], False, 1, [])
        assert entered.wait(timeout=2)
        backend.shutdown()
        assert backend._cache_refs is not None
        assert backend._thread.is_alive()
        with pytest.raises(RuntimeError, match="shut down"):
            backend.launch_copy([0], [1], True, 2, [])
    finally:
        release.set()
        backend._thread.join(timeout=2)
    assert not backend._thread.is_alive()
    assert backend._cache_refs is None
    assert not backend._keep_alive
    backend._load_stream.synchronize.assert_called_once()
    backend._store_stream.synchronize.assert_called_once()


def test_failed_shutdown_sync_retains_owners_and_can_retry(backend):
    backend.launch_copy([0], [1], False, 1, [])
    backend.drain_submissions()
    backend._load_stream.synchronize.side_effect = [RuntimeError("sync failed"), None]
    backend._SHUTDOWN_TIMEOUT = 0.01
    backend.shutdown()
    assert backend._cache_refs is not None
    assert backend._keep_alive
    backend.shutdown()
    backend._thread.join(timeout=2)
    assert not backend._thread.is_alive()
    assert backend._cache_refs is None
    assert not backend._keep_alive


def test_fifo_completion_never_publishes_a_later_ready_event(npu):
    worker = make_worker(MagicMock())
    first, second = FakeEvent(), FakeEvent(ready=True)
    worker._load_events = [(2, first), (3, second)]
    assert worker._poll_stream_events(False) == -1
    worker._backend.release_completed.assert_not_called()
    first.ready = True
    assert worker._poll_stream_events(False) == 3
    assert [call.args for call in worker._backend.release_completed.call_args_list] == [(False, 2), (False, 3)]


def test_failed_flush_does_not_advance_watermark_or_release_descriptors(npu):
    worker = make_worker(MagicMock())
    event = MagicMock()
    event.synchronize.side_effect = RuntimeError("device failure")
    worker._load_events = [(1, event)]
    with pytest.raises(RuntimeError, match="device failure"):
        worker._flush_and_sync_all()
    assert worker._load_hwm == -1
    assert worker._load_events == [(1, event)]
    worker._backend.release_completed.assert_not_called()


def test_each_store_step_uses_a_fresh_compute_dependency(npu):
    worker = make_worker(MagicMock())
    for event_idx in [1, 2]:
        worker.bind_connector_metadata(
            SimpleCPUOffloadMetadata(store_event=event_idx, store_gpu_blocks=[0], store_cpu_blocks=[1])
        )
        # No-forward steps still submit the store through metadata cleanup.
        worker.clear_connector_metadata()
    calls = worker._backend.launch_copy.call_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["wait_event"] is not calls[1].kwargs["wait_event"]
    assert all(call.kwargs["wait_event"].recorded_stream is npu.current_stream() for call in calls)


def test_no_preemption_does_not_drain_or_synchronize(npu):
    worker = make_worker(MagicMock())
    worker.handle_preemptions(SimpleCPUOffloadMetadata(need_flush=False))
    worker._backend.drain_submissions.assert_not_called()


def test_device_binding_failure_is_reported_without_stranding_queue(npu, monkeypatch):
    attempted = threading.Event()
    original = npu.set_device

    def fail(device):
        attempted.set()
        raise RuntimeError("set device failed")

    npu.set_device = fail
    backend = copy_backend.NPUDmaCopyBackend()
    try:
        caches = {"kv": torch.zeros((2, 4), dtype=torch.uint8)}
        backend.init(caches, caches, torch.device("cpu"), MagicMock(), MagicMock())
        assert attempted.wait(timeout=2)
        with pytest.raises(RuntimeError, match="copy worker failed") as error:
            backend.drain_submissions()
        assert "set device failed" in str(error.value.__cause__)
        assert backend._queue.unfinished_tasks == 0
    finally:
        npu.set_device = original
        backend.shutdown()


def test_shutdown_cannot_admit_a_job_after_the_stop_marker(backend, npu):
    entered, release = threading.Event(), threading.Event()
    failures = []

    class PausedBarrier(FakeEvent):
        def record(self, stream):
            entered.set()
            assert release.wait(timeout=2)

    npu.Event = PausedBarrier

    def submit():
        try:
            backend.launch_copy([0], [1], False, 1, [])
        except RuntimeError as exc:
            failures.append(str(exc))

    submitter = threading.Thread(target=submit)
    submitter.start()
    try:
        assert entered.wait(timeout=2)
        backend.shutdown()
    finally:
        release.set()
        submitter.join(timeout=2)
    assert not submitter.is_alive()
    assert failures == ["KV copy backend is shut down"]
    assert backend._queue.unfinished_tasks == 0
    assert backend._queue.empty()


def test_block_lists_are_snapshotted_before_worker_dispatch(backend, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    captured = []
    original = copy_backend.copy_blocks

    def blocked(src, dst, *args, **kwargs):
        entered.set()
        assert release.wait(timeout=2)
        captured.append((list(src), list(dst)))
        return original(src, dst, *args, **kwargs)

    monkeypatch.setattr(copy_backend, "copy_blocks", blocked)
    source, destination = [0], [1]
    try:
        backend.launch_copy(source, destination, False, 1, [])
        assert entered.wait(timeout=2)
        source[:] = [2]
        destination[:] = [3]
    finally:
        release.set()
    backend.drain_submissions()
    assert captured == [([0], [1])]


def test_empty_transfer_does_not_call_dma_but_completes_its_event(backend, monkeypatch):
    swap = MagicMock()
    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", swap)
    worker = make_worker(backend)
    backend.launch_copy([], [], False, 1, worker._load_events)
    worker._flush_and_sync_all()
    swap.assert_not_called()
    assert worker._load_hwm == 1
    assert not backend._keep_alive


def test_poll_stream_events_does_not_block_on_inflight_submission(backend, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = copy_backend.copy_blocks

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=2)
        return original(*args, **kwargs)

    monkeypatch.setattr(copy_backend, "copy_blocks", blocked)
    worker = make_worker(backend)
    backend._SUBMISSION_TIMEOUT = 0.05
    try:
        backend.launch_copy([0], [1], False, 1, worker._load_events)
        assert entered.wait(timeout=2)
        # Polling must return immediately instead of waiting on drain_submissions().
        assert worker._poll_stream_events(False) == -1
    finally:
        release.set()
        backend._SUBMISSION_TIMEOUT = 2.0
        backend.drain_submissions()
    worker._load_events[0][1].ready = True
    assert worker._poll_stream_events(False) == 1


def test_copy_blocks_coalesces_contiguous_runs_only(monkeypatch):
    src = {"k": torch.zeros((16, 8), dtype=torch.int8), "v": torch.zeros((16, 4), dtype=torch.int8)}
    dst = {"k": torch.zeros((16, 8), dtype=torch.int8), "v": torch.zeros((16, 4), dtype=torch.int8)}
    params = npu_mem_ops.build_params(src, dst, npu_mem_ops.DIRECTION_H2D)
    captured = []

    def capture(s, d, sz, direction):
        captured.append((s.tolist(), d.tolist(), sz.tolist(), direction))

    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", capture, raising=False)
    npu_mem_ops.copy_blocks([2, 3, 4, 10, 11], [5, 6, 7, 9, 8], params)
    assert len(captured) == 1
    s_ptrs, d_ptrs, sizes, direction = captured[0]
    assert direction == npu_mem_ops.DIRECTION_H2D
    assert sizes == [24, 8, 8, 12, 4, 4]
    assert s_ptrs[0] == src["k"].data_ptr() + 2 * 8
    assert d_ptrs[0] == dst["k"].data_ptr() + 5 * 8
    assert s_ptrs[1] == src["k"].data_ptr() + 10 * 8
    assert d_ptrs[1] == dst["k"].data_ptr() + 9 * 8
    assert s_ptrs[2] == src["k"].data_ptr() + 11 * 8
    assert d_ptrs[2] == dst["k"].data_ptr() + 8 * 8


def test_staged_copy_context_byte_exact_h2d_and_d2h(npu):
    torch.manual_seed(1234)
    # Heterogeneous per-layer block sizes exercising int64 (256), int32 (100), int8 (65)
    npu_caches = {
        "layer0": torch.randint(-128, 127, (32, 256), dtype=torch.int8),
        "layer1": torch.randint(-128, 127, (32, 100), dtype=torch.int8),
        "layer2": torch.randint(-128, 127, (32, 64), dtype=torch.int8),
        "layer3": torch.randint(-128, 127, (32, 65), dtype=torch.int8),
    }
    cpu_caches = {
        "layer0": torch.randint(-128, 127, (40, 256), dtype=torch.int8),
        "layer1": torch.randint(-128, 127, (40, 100), dtype=torch.int8),
        "layer2": torch.randint(-128, 127, (40, 64), dtype=torch.int8),
        "layer3": torch.randint(-128, 127, (40, 65), dtype=torch.int8),
    }
    # Force chunk_blocks=3 so 10-block transfers exercise 4 ping-pong chunks + remainder chunk
    ctx = npu_mem_ops.StagedCopyContext(
        list(npu_caches.values()),
        list(cpu_caches.values()),
        [256, 100, 64, 65],
        torch.device("cpu"),
        chunk_blocks=3,
        pin_memory=False,
    )
    assert ctx._view_dtypes == [torch.int64, torch.int32, torch.int64, torch.int8]
    load_stream = MagicMock()
    store_stream = MagicMock()

    # 1. Scattered H2D (10 blocks -> 4 chunks: 3, 3, 3, 1)
    src_h2d = [35, 2, 19, 18, 17, 0, 39, 7, 8, 9]
    dst_h2d = [10, 1, 25, 4, 29, 0, 31, 14, 15, 16]
    expected_cpu = {k: v[src_h2d].clone() for k, v in cpu_caches.items()}
    keep = []
    ctx.copy_h2d(src_h2d, dst_h2d, load_stream, keep_alive=keep)
    assert len(keep) == 1  # single dst index tensor retained
    for k in npu_caches:
        assert torch.equal(npu_caches[k][dst_h2d], expected_cpu[k])

    # 2. Scattered D2H right after H2D (verifies cross-stream wait_event on shared npu_staging)
    src_d2h = [0, 31, 14, 15, 16, 10, 1, 25, 4, 29]
    dst_d2h = [38, 37, 20, 21, 22, 5, 6, 3, 11, 12]
    expected_npu = {k: v[src_d2h].clone() for k, v in npu_caches.items()}
    ctx.copy_d2h(src_d2h, dst_d2h, store_stream)
    assert store_stream.wait_event.call_count == 1
    for k in cpu_caches:
        assert torch.equal(cpu_caches[k][dst_d2h], expected_npu[k])

    # 3. Contiguous H2D right after D2H (verifies fast contiguous slice path + cross-stream wait_event)
    src_c = [20, 21, 22, 23, 24, 25, 26]
    dst_c = [2, 3, 4, 5, 6, 7, 8]
    expected_c = {k: v[src_c].clone() for k, v in cpu_caches.items()}
    keep_c = []
    ctx.copy_h2d(src_c, dst_c, load_stream, keep_alive=keep_c)
    assert keep_c == []  # contiguous dst needs no index tensor
    assert load_stream.wait_event.call_count == 1
    for k in npu_caches:
        assert torch.equal(npu_caches[k][dst_c], expected_c[k])

    # 4. Single-block back-to-back H2D (verifies ping-pong slot alternation across jobs)
    ctx.copy_h2d([30], [20], load_stream)
    ctx.copy_h2d([31], [21], load_stream)
    for k in npu_caches:
        assert torch.equal(npu_caches[k][20], cpu_caches[k][30])
        assert torch.equal(npu_caches[k][21], cpu_caches[k][31])

    # 5. Empty transfer is a no-op
    ctx.copy_h2d([], [], load_stream)
    ctx.copy_d2h([], [], store_stream)


def test_staged_copy_backend_end_to_end(npu):
    torch.manual_seed(99)
    npu_caches = {"kv": torch.zeros((16, 128), dtype=torch.int8)}
    cpu_caches = {"kv": torch.randint(-128, 127, (16, 128), dtype=torch.int8)}
    load_stream = MagicMock()
    store_stream = MagicMock()
    be = copy_backend.NPUDmaCopyBackend()
    be.init(npu_caches, cpu_caches, torch.device("cpu"), load_stream, store_stream)
    # Inject StagedCopyContext on CPU device to test full copy_loop integration
    be._staging = npu_mem_ops.StagedCopyContext(
        [npu_caches["kv"]], [cpu_caches["kv"]], [128], torch.device("cpu"), chunk_blocks=2, pin_memory=False
    )
    try:
        worker = make_worker(be)
        src_ids = [15, 3, 7, 1, 9]
        dst_ids = [2, 11, 0, 14, 6]
        expected = cpu_caches["kv"][src_ids].clone()
        be.launch_copy(src_ids, dst_ids, False, 1, worker._load_events)
        be.drain_submissions()
        assert torch.equal(npu_caches["kv"][dst_ids], expected)
        worker._load_events[0][1].ready = True
        assert worker._poll_stream_events(False) == 1

        # Store back to different CPU slots
        cpu_dst = [4, 5, 8, 10, 12]
        be.launch_copy(dst_ids, cpu_dst, True, 2, worker._store_events)
        be.drain_submissions()
        assert torch.equal(cpu_caches["kv"][cpu_dst], expected)
        worker._store_events[0][1].ready = True
        assert worker._poll_stream_events(True) == 2
    finally:
        be.shutdown()
