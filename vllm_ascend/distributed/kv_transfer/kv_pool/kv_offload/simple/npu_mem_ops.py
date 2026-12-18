"""Low-level NPU memory helpers: batched and staged-contiguous DMA transfers.

Mirrors :mod:`vllm.v1.simple_kv_offload.cuda_mem_ops` with two transfer paths:

1. :class:`StagedCopyContext` (default on NPU): gathers scattered KV blocks
   into a reusable contiguous staging buffer, issues a single bulk contiguous
   ``Tensor.copy_`` DMA per chunk, and scatters on the destination side.
   This reduces PCIe DMA descriptor count by >1,000x, avoiding the Ascend
   26.0.rc1 ``drv_devmm_host.ko`` ``devmm_srcu_base_work`` async-free backlog
   (2.0 TiB host OOM on PCIe 910B2) while boosting scattered throughput >8x.
2. :func:`copy_blocks` (fallback / CPU unit tests): coalesces contiguous
   ``(src_block, dst_block)`` runs and routes through
   ``torch.ops._C_ascend.swap_blocks_batch`` (``aclrtMemcpyBatchAsync``).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

# Direction codes shared with csrc/torch_binding.cpp::swap_blocks_batch.
DIRECTION_H2D = 0
DIRECTION_D2H = 1

_STAGING_ALIGN_BYTES = 64


class BatchMemcpyParams(NamedTuple):
    """Pre-computed per-tensor descriptors for batched block copy."""

    src_bases: np.ndarray  # [num_sub_tensors] int64 — data_ptr per tensor
    dst_bases: np.ndarray  # [num_sub_tensors] int64
    bpb: np.ndarray  # [num_sub_tensors] int64 — bytes per block
    num_sub_tensors: int
    direction: int  # DIRECTION_H2D or DIRECTION_D2H


def _ordered_tensors(caches: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    """Return values in insertion order (kept as a function for clarity)."""
    return list(caches.values())


def _as_2d_int8_view(tensor: torch.Tensor) -> torch.Tensor | None:
    """Return a contiguous ``[num_blocks, block_bytes]`` int8 view, or None."""
    if tensor.ndim == 2 and tensor.dtype == torch.int8 and tensor.is_contiguous():
        return tensor
    if tensor.ndim >= 2 and tensor.is_contiguous():
        return tensor.view(tensor.shape[0], -1).view(torch.int8)
    return None


def _is_contiguous_range(ids: list[int]) -> bool:
    n = len(ids)
    if n <= 1:
        return True
    first = ids[0]
    if ids[-1] - first != n - 1:
        return False
    if n <= 8:
        for i in range(1, n):
            if ids[i] != first + i:
                return False
        return True
    arr = np.asarray(ids, dtype=np.int64)
    return bool(np.all(arr[1:] == arr[:-1] + 1))


def _align_up(n: int, align: int = _STAGING_ALIGN_BYTES) -> int:
    return (n + align - 1) & ~(align - 1)


def build_params(
    src_caches: dict[str, torch.Tensor],
    dst_caches: dict[str, torch.Tensor],
    direction: int,
) -> BatchMemcpyParams:
    """Build cached pointer/stride descriptors for all sub-tensors.

    Both ``src_caches`` and ``dst_caches`` must have identical keys and a
    matching ``[num_blocks, block_bytes]`` layout (already prepared by
    :class:`SimpleCPUOffloadNPUWorker.register_kv_caches`).
    """
    assert list(src_caches.keys()) == list(dst_caches.keys()), "src/dst cache key order must match"
    src_tensors = _ordered_tensors(src_caches)
    dst_tensors = _ordered_tensors(dst_caches)

    src_bases: list[int] = []
    dst_bases: list[int] = []
    bpb: list[int] = []
    for s, d in zip(src_tensors, dst_tensors):
        s_bpb = s.stride(0) * s.element_size()
        d_bpb = d.stride(0) * d.element_size()
        assert s_bpb == d_bpb, f"per-block bytes mismatch src={s_bpb} dst={d_bpb}"
        src_bases.append(s.data_ptr())
        dst_bases.append(d.data_ptr())
        bpb.append(s_bpb)

    return BatchMemcpyParams(
        src_bases=np.array(src_bases, dtype=np.int64),
        dst_bases=np.array(dst_bases, dtype=np.int64),
        bpb=np.array(bpb, dtype=np.int64),
        num_sub_tensors=len(src_tensors),
        direction=direction,
    )


def copy_blocks(
    src_block_ids: list[int],
    dst_block_ids: list[int],
    params: BatchMemcpyParams,
    *,
    keep_alive: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Issue a batched async DMA on the *current* NPU stream.

    The caller is expected to be inside a ``torch.npu.stream(...)``
    context so the issued copies bind to the dedicated transfer stream.
    Retain the returned descriptors until the stream event completes. Passing
    ``keep_alive`` also retains them if the device call fails after submission.
    """
    n = len(src_block_ids)
    assert n == len(dst_block_ids), "src/dst block counts must match"
    if n == 0:
        return None

    src_ids = np.asarray(src_block_ids, dtype=np.int64)
    dst_ids = np.asarray(dst_block_ids, dtype=np.int64)

    # Coalesce contiguous (src_block, dst_block) runs so each run becomes a
    # single larger DMA descriptor per sub-tensor while preserving exact bytes.
    if n > 1:
        breaks = np.empty(n, dtype=bool)
        breaks[0] = True
        breaks[1:] = (src_ids[1:] != src_ids[:-1] + 1) | (dst_ids[1:] != dst_ids[:-1] + 1)
        run_starts = np.flatnonzero(breaks)
        run_lens = np.diff(np.append(run_starts, n)).astype(np.int64, copy=False)
        src_starts = src_ids[run_starts]
        dst_starts = dst_ids[run_starts]
    else:
        src_starts = src_ids
        dst_starts = dst_ids
        run_lens = np.ones(1, dtype=np.int64)

    # Layout: (num_sub_tensors, num_runs) flattened — contract of swap_blocks_batch.
    bpb_col = params.bpb[:, None]
    src_all = (params.src_bases[:, None] + src_starts[None, :] * bpb_col).ravel()
    dst_all = (params.dst_bases[:, None] + dst_starts[None, :] * bpb_col).ravel()
    sz_all = (bpb_col * run_lens[None, :]).ravel()

    batch_src = torch.from_numpy(src_all)
    batch_dst = torch.from_numpy(dst_all)
    batch_sizes = torch.from_numpy(sz_all)

    descriptors = (batch_src, batch_dst, batch_sizes)
    if keep_alive is not None:
        keep_alive.extend(descriptors)
    torch.ops._C_ascend.swap_blocks_batch(batch_src, batch_dst, batch_sizes, params.direction)
    return descriptors


def _select_copy_dtype(npu_t: torch.Tensor, cpu_t: torch.Tensor, bpb: int) -> tuple[torch.dtype, int]:
    """Choose the widest aligned integer dtype for fast index_select/index_copy_."""
    n_ptr = npu_t.data_ptr()
    c_ptr = cpu_t.data_ptr()
    if bpb % 8 == 0 and n_ptr % 8 == 0 and c_ptr % 8 == 0:
        return torch.int64, bpb // 8
    if bpb % 4 == 0 and n_ptr % 4 == 0 and c_ptr % 4 == 0:
        return torch.int32, bpb // 4
    return torch.int8, bpb


class StagedCopyContext:
    """Chunked contiguous staging buffers for zero-leak bulk PCIe DMA.

    Uses a single shared device staging buffer (default ~32 MB HBM) fenced
    across load/store streams with an event, plus ping-pong pinned host
    staging buffers (2 per direction) so CPU gather/scatter overlaps with
    bulk PCIe DMA without ever overwriting an in-flight buffer.
    """

    def __init__(
        self,
        npu_tensors: list[torch.Tensor],
        cpu_tensors: list[torch.Tensor],
        bpb: list[int],
        device: torch.device,
        chunk_blocks: int,
        pin_memory: bool,
    ) -> None:
        self.bpb = bpb
        self.device = device
        self.chunk_blocks = chunk_blocks
        self.buffer_bytes = sum(_align_up(chunk_blocks * b) for b in bpb)

        self._view_dtypes: list[torch.dtype] = []
        self._view_widths: list[int] = []
        self.npu_tensors: list[torch.Tensor] = []
        self.cpu_tensors: list[torch.Tensor] = []
        for nt, ct, b in zip(npu_tensors, cpu_tensors, bpb):
            dt, width = _select_copy_dtype(nt, ct, b)
            self._view_dtypes.append(dt)
            self._view_widths.append(width)
            self.npu_tensors.append(nt.view(dt))
            self.cpu_tensors.append(ct.view(dt))

        self.npu_staging = torch.empty((self.buffer_bytes,), dtype=torch.int8, device=device)
        self.cpu_load_staging = [
            torch.empty((self.buffer_bytes,), dtype=torch.int8, device="cpu", pin_memory=pin_memory)
            for _ in range(2)
        ]
        self.cpu_store_staging = [
            torch.empty((self.buffer_bytes,), dtype=torch.int8, device="cpu", pin_memory=pin_memory)
            for _ in range(2)
        ]

        # Per-slot events guarding reuse of cpu_load_staging[slot] across
        # chunks and across consecutive H2D jobs.
        self._h2d_slot_events: list[torch.npu.Event | None] = [None, None]
        self._h2d_slot = 0
        # Event fencing the shared npu_staging buffer when switching between
        # load_stream and store_stream.
        self._npu_staging_ready: torch.npu.Event | None = None
        self._last_npu_stream_is_store: bool | None = None

    @classmethod
    def try_create(
        cls,
        npu_caches: dict[str, torch.Tensor],
        cpu_caches: dict[str, torch.Tensor],
        device: torch.device,
        budget_mb: float,
        *,
        pin_memory: bool,
    ) -> StagedCopyContext | None:
        if budget_mb <= 0 or not npu_caches:
            return None
        if list(npu_caches.keys()) != list(cpu_caches.keys()):
            return None

        npu_views: list[torch.Tensor] = []
        cpu_views: list[torch.Tensor] = []
        bpb: list[int] = []
        for n_t, c_t in zip(_ordered_tensors(npu_caches), _ordered_tensors(cpu_caches)):
            nv = _as_2d_int8_view(n_t)
            cv = _as_2d_int8_view(c_t)
            if nv is None or cv is None or nv.shape[1] != cv.shape[1]:
                return None
            npu_views.append(nv)
            cpu_views.append(cv)
            bpb.append(int(nv.shape[1]))

        total_bpb = sum(bpb)
        if total_bpb <= 0:
            return None
        budget_bytes = int(budget_mb * 1024 * 1024)
        chunk_blocks = max(1, min(256, budget_bytes // total_bpb))
        return cls(npu_views, cpu_views, bpb, device, chunk_blocks, pin_memory)

    def _chunk_layout(self, m: int) -> tuple[list[tuple[int, int]], int]:
        spans: list[tuple[int, int]] = []
        offset = 0
        for b in self.bpb:
            size = m * b
            spans.append((offset, offset + size))
            offset += _align_up(size)
        return spans, offset

    def _gather_from_tensors(
        self,
        src_tensors: list[torch.Tensor],
        block_ids: list[int],
        idx_tensor: torch.Tensor | None,
        staging: torch.Tensor,
        spans: list[tuple[int, int]],
    ) -> None:
        m = len(block_ids)
        if _is_contiguous_range(block_ids):
            start = block_ids[0]
            end = start + m
            for src_t, dt, w, (off, stop) in zip(src_tensors, self._view_dtypes, self._view_widths, spans):
                staging[off:stop].view(dt).view(m, w).copy_(src_t[start:end])
        else:
            assert idx_tensor is not None
            for src_t, dt, w, (off, stop) in zip(src_tensors, self._view_dtypes, self._view_widths, spans):
                torch.index_select(src_t, 0, idx_tensor, out=staging[off:stop].view(dt).view(m, w))

    def _scatter_to_tensors(
        self,
        dst_tensors: list[torch.Tensor],
        block_ids: list[int],
        idx_tensor: torch.Tensor | None,
        staging: torch.Tensor,
        spans: list[tuple[int, int]],
    ) -> None:
        m = len(block_ids)
        if _is_contiguous_range(block_ids):
            start = block_ids[0]
            end = start + m
            for dst_t, dt, w, (off, stop) in zip(dst_tensors, self._view_dtypes, self._view_widths, spans):
                dst_t[start:end].copy_(staging[off:stop].view(dt).view(m, w))
        else:
            assert idx_tensor is not None
            for dst_t, dt, w, (off, stop) in zip(dst_tensors, self._view_dtypes, self._view_widths, spans):
                dst_t.index_copy_(0, idx_tensor, staging[off:stop].view(dt).view(m, w))

    def copy_h2d(
        self,
        src_block_ids: list[int],
        dst_block_ids: list[int],
        stream: torch.npu.Stream,
        *,
        keep_alive: list[torch.Tensor] | None = None,
    ) -> None:
        """Copy scattered CPU blocks to NPU using ping-pong staged bulk DMA.

        Must be called inside ``with torch.npu.stream(stream):`` after any
        caller ``wait_event``.
        """
        n = len(src_block_ids)
        assert n == len(dst_block_ids), "src/dst block counts must match"
        if n == 0:
            return

        if self._npu_staging_ready is not None and self._last_npu_stream_is_store is True:
            stream.wait_event(self._npu_staging_ready)

        # Transfer destination indices to device once per job if non-contiguous.
        dst_idx_npu: torch.Tensor | None = None
        if not _is_contiguous_range(dst_block_ids):
            dst_idx_npu = torch.tensor(dst_block_ids, dtype=torch.int64).to(self.device)
            if keep_alive is not None:
                keep_alive.append(dst_idx_npu)

        chunk_size = self.chunk_blocks
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            src_chunk = src_block_ids[start:end]
            dst_chunk = dst_block_ids[start:end]
            m = end - start
            spans, used_bytes = self._chunk_layout(m)

            slot = self._h2d_slot
            self._h2d_slot ^= 1

            # Wait for any earlier H2D DMA still reading this host slot.
            prev_ev = self._h2d_slot_events[slot]
            if prev_ev is not None:
                prev_ev.synchronize()

            cpu_stg = self.cpu_load_staging[slot]
            src_idx_cpu = None if _is_contiguous_range(src_chunk) else torch.tensor(src_chunk, dtype=torch.int64)
            self._gather_from_tensors(self.cpu_tensors, src_chunk, src_idx_cpu, cpu_stg, spans)

            # Single contiguous H2D DMA for the entire chunk across all layers.
            self.npu_staging[:used_bytes].copy_(cpu_stg[:used_bytes], non_blocking=True)
            dma_done = torch.npu.Event()
            dma_done.record(stream)
            self._h2d_slot_events[slot] = dma_done

            # Scatter on NPU HBM (strictly ordered after H2D copy on the same stream).
            dst_idx_chunk = None if dst_idx_npu is None else dst_idx_npu[start:end]
            self._scatter_to_tensors(self.npu_tensors, dst_chunk, dst_idx_chunk, self.npu_staging, spans)

        ready = torch.npu.Event()
        ready.record(stream)
        self._npu_staging_ready = ready
        self._last_npu_stream_is_store = False

    def copy_d2h(
        self,
        src_block_ids: list[int],
        dst_block_ids: list[int],
        stream: torch.npu.Stream,
        *,
        keep_alive: list[torch.Tensor] | None = None,
    ) -> None:
        """Copy scattered NPU blocks to CPU using ping-pong staged bulk DMA.

        Must be called inside ``with torch.npu.stream(stream):`` after any
        caller ``wait_event``. Completes all host-side scatters into
        ``cpu_tensors`` before returning so the caller's final stream event
        accurately signals full CPU visibility.
        """
        n = len(src_block_ids)
        assert n == len(dst_block_ids), "src/dst block counts must match"
        if n == 0:
            return

        if self._npu_staging_ready is not None and self._last_npu_stream_is_store is False:
            stream.wait_event(self._npu_staging_ready)

        src_idx_npu: torch.Tensor | None = None
        if not _is_contiguous_range(src_block_ids):
            src_idx_npu = torch.tensor(src_block_ids, dtype=torch.int64).to(self.device)
            if keep_alive is not None:
                keep_alive.append(src_idx_npu)

        chunk_size = self.chunk_blocks
        slot = 0
        pending: tuple[int, list[int], list[tuple[int, int]], torch.npu.Event] | None = None

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            src_chunk = src_block_ids[start:end]
            dst_chunk = dst_block_ids[start:end]
            m = end - start
            spans, used_bytes = self._chunk_layout(m)

            # Gather on NPU HBM and issue 1 contiguous D2H DMA into cpu_store_staging[slot].
            src_idx_chunk = None if src_idx_npu is None else src_idx_npu[start:end]
            self._gather_from_tensors(self.npu_tensors, src_chunk, src_idx_chunk, self.npu_staging, spans)

            cpu_stg = self.cpu_store_staging[slot]
            cpu_stg[:used_bytes].copy_(self.npu_staging[:used_bytes], non_blocking=True)
            dma_done = torch.npu.Event()
            dma_done.record(stream)

            # Overlap CPU scatter of the previous slot with the current chunk's NPU DMA.
            if pending is not None:
                p_slot, p_dst, p_spans, p_ev = pending
                p_ev.synchronize()
                p_idx_cpu = None if _is_contiguous_range(p_dst) else torch.tensor(p_dst, dtype=torch.int64)
                self._scatter_to_tensors(self.cpu_tensors, p_dst, p_idx_cpu, self.cpu_store_staging[p_slot], p_spans)

            pending = (slot, dst_chunk, spans, dma_done)
            slot ^= 1

        ready = torch.npu.Event()
        ready.record(stream)
        self._npu_staging_ready = ready
        self._last_npu_stream_is_store = True

        # Drain the final chunk into cpu_tensors before caller publishes completion event.
        if pending is not None:
            p_slot, p_dst, p_spans, p_ev = pending
            p_ev.synchronize()
            p_idx_cpu = None if _is_contiguous_range(p_dst) else torch.tensor(p_dst, dtype=torch.int64)
            self._scatter_to_tensors(self.cpu_tensors, p_dst, p_idx_cpu, self.cpu_store_staging[p_slot], p_spans)
