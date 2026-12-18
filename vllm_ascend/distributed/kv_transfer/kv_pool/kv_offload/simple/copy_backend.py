"""DMA copy backend for NPU<->CPU block transfers.

Mirrors :class:`vllm.v1.simple_kv_offload.copy_backend.DmaCopyBackend`.
On real NPU devices, defaults to chunked contiguous staging DMA
(:class:`StagedCopyContext`) to avoid the Ascend 26.0.rc1
``drv_devmm_host.ko`` ``devmm_srcu_base_work`` memory-leak bottleneck on
high-descriptor-count ``aclrtMemcpyBatchAsync`` transfers. Set
``VLLM_ASCEND_KV_OFFLOAD_STAGING_MB=0`` to force the legacy
``swap_blocks_batch`` path.
"""

from __future__ import annotations

import os
import queue
import threading

import torch
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.npu_mem_ops import (
    DIRECTION_D2H,
    DIRECTION_H2D,
    BatchMemcpyParams,
    StagedCopyContext,
    build_params,
    copy_blocks,
)


class NPUDmaCopyBackend:
    """Submit asynchronous DMA and retain its descriptors until completion."""

    _SUBMISSION_TIMEOUT = float(os.getenv("VLLM_ASCEND_KV_OFFLOAD_DRAIN_TIMEOUT", "180.0"))
    _SHUTDOWN_TIMEOUT = 5.0
    _STAGING_BUDGET_MB = float(os.getenv("VLLM_ASCEND_KV_OFFLOAD_STAGING_MB", "32.0"))

    def __init__(self) -> None:
        self._store_params: BatchMemcpyParams | None = None
        self._load_params: BatchMemcpyParams | None = None
        self._staging: StagedCopyContext | None = None
        self._load_stream: torch.npu.Stream | None = None
        self._store_stream: torch.npu.Stream | None = None
        self._device: torch.device | None = None
        self._queue: queue.Queue | None = None
        self._thread: threading.Thread | None = None
        self._shutdown = False
        self._submission_lock = threading.Lock()
        self._copy_error: Exception | None = None
        self._keep_alive: dict[tuple[bool, int], list[torch.Tensor]] = {}
        self._keep_alive_lock = threading.Lock()
        self._cache_refs: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None
        self._cleanup_retry = threading.Event()

    def init(
        self,
        npu_caches: dict[str, torch.Tensor],
        cpu_caches: dict[str, torch.Tensor],
        device: torch.device,
        load_stream: torch.npu.Stream,
        store_stream: torch.npu.Stream,
    ) -> None:
        self._load_stream = load_stream
        self._store_stream = store_stream
        self._device = device
        # Keep the backing buffers alive even if worker shutdown times out.
        self._cache_refs = (npu_caches, cpu_caches)
        self._store_params = build_params(npu_caches, cpu_caches, DIRECTION_D2H)
        self._load_params = build_params(cpu_caches, npu_caches, DIRECTION_H2D)
        self._staging = None
        if device.type == "npu" and self._STAGING_BUDGET_MB > 0:
            pin_memory = any(t.is_pinned() for t in cpu_caches.values())
            try:
                self._staging = StagedCopyContext.try_create(
                    npu_caches,
                    cpu_caches,
                    device,
                    self._STAGING_BUDGET_MB,
                    pin_memory=pin_memory,
                )
                if self._staging is not None:
                    logger.info(
                        "NPUDmaCopyBackend: enabled chunked contiguous staging DMA "
                        "(chunk_blocks=%d, npu_staging=%.2f MB, pin_memory=%s)",
                        self._staging.chunk_blocks,
                        self._staging.buffer_bytes / (1024**2),
                        pin_memory,
                    )
            except Exception:
                logger.exception(
                    "NPUDmaCopyBackend: failed to allocate staging buffers; falling back to swap_blocks_batch"
                )
                self._staging = None
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._copy_loop, name="npu-kv-offload-copy", daemon=True)
        self._thread.start()

    def launch_copy(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
        event_idx: int,
        events_list: list[tuple[int, torch.npu.Event]],
        wait_event: torch.npu.Event | None = None,
    ) -> None:
        if self._shutdown:
            raise RuntimeError("KV copy backend is shut down")
        self.check_error()
        params = self._store_params if is_store else self._load_params
        assert params is not None and self._queue is not None
        if wait_event is None:
            # Loads must also follow earlier compute writes to their pages.
            wait_event = torch.npu.Event()
            wait_event.record(torch.npu.current_stream())
        with self._submission_lock:
            if self._shutdown:
                raise RuntimeError("KV copy backend is shut down")
            self.check_error()
            self._queue.put((list(src_blocks), list(dst_blocks), params, is_store, event_idx, events_list, wait_event))

    def check_error(self) -> None:
        if self._copy_error is not None:
            raise RuntimeError("NPU KV copy worker failed") from self._copy_error

    def drain_submissions(self) -> None:
        """Wait for event publication, without synchronizing device work."""
        if self._queue is not None:
            with self._queue.all_tasks_done:
                drained = self._queue.all_tasks_done.wait_for(
                    lambda: self._queue.unfinished_tasks == 0, timeout=self._SUBMISSION_TIMEOUT
                )
            if not drained:
                self.check_error()
                raise TimeoutError("NPU KV copy submission drain timed out")
        self.check_error()

    def release_completed(self, is_store: bool, event_idx: int) -> None:
        """Release descriptors only after the caller observes DMA completion."""
        with self._keep_alive_lock:
            self._keep_alive.pop((is_store, event_idx), None)

    def shutdown(self) -> None:
        with self._submission_lock:
            if not self._shutdown:
                self._shutdown = True
                if self._queue is not None:
                    self._queue.put(None)
            else:
                # Retry a failed device cleanup without dropping DMA owners.
                self._cleanup_retry.set()
        if self._thread is not None:
            self._thread.join(timeout=self._SHUTDOWN_TIMEOUT)
            if self._thread.is_alive():
                logger.warning("NPU KV copy shutdown is still draining; retaining DMA buffers")

    def _finish_shutdown(self) -> None:
        # The existing copy thread owns cleanup too, so shutdown remains safe
        # when interpreter teardown prevents creating additional threads.
        while True:
            try:
                if self._device is not None:
                    torch.npu.set_device(self._device)
                for stream in (self._load_stream, self._store_stream):
                    if stream is not None:
                        stream.synchronize()
            except Exception:
                logger.exception("NPU KV copy cleanup failed; retaining DMA buffers until cleanup can be retried")
                # This daemon owns self and its buffers until a subsequent
                # shutdown retries successfully or the process exits.
                self._cleanup_retry.wait()
                self._cleanup_retry.clear()
                continue
            with self._keep_alive_lock:
                self._keep_alive.clear()
            self._staging = None
            self._cache_refs = None
            return

    def _copy_loop(self) -> None:
        assert self._device is not None
        assert self._queue is not None
        assert self._load_stream is not None
        assert self._store_stream is not None
        try:
            torch.npu.set_device(self._device)
        except Exception as exc:
            self._copy_error = exc
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    self._finish_shutdown()
                    return
                # Drain after failures as well, so callers receive the error
                # instead of waiting indefinitely for a stranded queue item.
                if self._copy_error is not None:
                    continue
                src, dst, params, is_store, event_idx, events_list, wait_event = item
                stream = self._store_stream if is_store else self._load_stream
                key = (is_store, event_idx)
                with self._keep_alive_lock:
                    if key in self._keep_alive:
                        raise RuntimeError(f"Duplicate in-flight KV copy event: {key}")
                    descriptors: list[torch.Tensor] = []
                    self._keep_alive[key] = descriptors
                with torch.npu.stream(stream):
                    if wait_event is not None:
                        stream.wait_event(wait_event)
                    if self._staging is not None:
                        if is_store:
                            self._staging.copy_d2h(src, dst, stream, keep_alive=descriptors)
                        else:
                            self._staging.copy_h2d(src, dst, stream, keep_alive=descriptors)
                    else:
                        copy_blocks(src, dst, params, keep_alive=descriptors)
                    event = torch.npu.Event()
                    event.record(stream)
                events_list.append((event_idx, event))
            except Exception as exc:
                self._copy_error = exc
            finally:
                # Drop loop-local references; _keep_alive retains the
                # descriptor list until the main thread observes completion.
                item = None
                descriptors = None
                self._queue.task_done()
