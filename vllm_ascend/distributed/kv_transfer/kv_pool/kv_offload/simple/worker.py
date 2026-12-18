"""Worker-side handler for the Ascend ``SimpleCPUOffloadConnector``.

Subclasses :class:`vllm.v1.simple_kv_offload.worker.SimpleCPUOffloadWorker`
and only overrides what differs on NPU:

* ``__init__`` swaps the CUDA copy backend for the NPU one. Step-time
  state (event lists, hwm cursors, pending sets, completed-store map)
  is fully inherited.
* ``register_kv_caches`` covers separate K/V allocations and every physical
  page grid in layerwise shared allocations. The runner also over-allocates
  buffers for 2 MiB alignment, so view sizing comes from the configured
  placements and tensor strides rather than ``storage.nbytes()``.
  The CPU mirrors are pinned via plain
  ``torch.zeros(pin_memory=True)`` since ``cudaHostRegister`` is
  CUDA-only, and transfer streams drop the lowest-priority hint that
  ``torch.npu.Stream`` does not yet expose.

Loads use upstream ``start_load_kv``; stores use NPU compute barriers in
``wait_for_save``. Completion polling and preemption flushes drain host
submissions before observing events and release DMA descriptors only after
the corresponding device transfer completes.
"""

import copy
from typing import TYPE_CHECKING

import torch
from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.kv_cache_interface import FullAttentionSpec, MLAAttentionSpec, UniformTypeKVCacheSpecs
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import reconstruct_shared_pages
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.copy_backend import (
    NPUDmaCopyBackend,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


def _flatten_kv_value(
    value: torch.Tensor | tuple | list,
) -> list[torch.Tensor]:
    """Yield every constituent tensor of a per-layer KV-cache entry.

    On Ascend, attention layers register ``kv_caches[name]`` as a tuple
    of independently-allocated tensors (e.g. ``(k_cache, v_cache)``);
    Mamba layers register a list. Each tensor has its own backing
    storage and shape ``[num_blocks, ...]``.
    """
    if isinstance(value, torch.Tensor):
        return [value]
    assert isinstance(value, (tuple, list)), f"unexpected kv_caches value type: {type(value)}"
    return [t for t in value if isinstance(t, torch.Tensor)]


class SimpleCPUOffloadNPUWorker(SimpleCPUOffloadWorker):
    """NPU-flavored ``SimpleCPUOffloadWorker``.

    The inherited ``gpu_kv_caches`` field holds NPU caches on this
    platform — kept as-is for parent-class compatibility.
    """

    # CI skips analysis of vLLM imports. The NPU event implements the same
    # record/query/synchronize API as torch.Event.
    _store_compute_done: torch.Event | None

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: "KVCacheConfig | None",
        cpu_capacity_bytes: int,
    ) -> None:
        super().__init__(vllm_config, kv_cache_config, cpu_capacity_bytes)
        # Replace the CUDA backend created by ``super().__init__``.
        # ``DmaCopyBackend.__init__`` only assigns None defaults — no
        # CUDA resource was allocated, so the transient instance is
        # just GC'd.
        self._backend = NPUDmaCopyBackend()

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor | tuple | list],
    ) -> None:
        """Register NPU KV caches and allocate pinned CPU mirrors.

        For every physical page grid backing ``kv_caches`` we expose a
        contiguous ``[num_blocks, block_bytes]`` int8 view. The batch
        memcpy backend then strides blocks uniformly across all such
        sub-tensors in a single ``aclrtMemcpyBatchAsync`` call.
        """
        if not kv_caches:
            logger.warning("No NPU KV caches to offload.")
            return

        first_tensors = _flatten_kv_value(next(iter(kv_caches.values())))
        if not first_tensors:
            raise ValueError("KV cache layer has no tensors")
        self.device = first_tensors[0].device

        assert self.kv_cache_config is not None
        num_blocks = self.kv_cache_config.num_blocks

        if num_blocks <= 0:
            raise ValueError("KV cache must contain at least one block")
        block_dims = {}
        for group in getattr(self.kv_cache_config, "kv_cache_groups", ()):
            for name in group.layer_names:
                spec = group.kv_cache_spec
                if isinstance(spec, UniformTypeKVCacheSpecs):
                    spec = spec.kv_cache_specs[name]
                value = kv_caches.get(name)
                # Combined attention uses (2, blocks, block_size, heads, dim).
                # A tuple/list instead contains separate blocks-outermost planes.
                if (
                    isinstance(value, torch.Tensor)
                    and value.ndim == 5
                    and value.shape[0] == 2
                    and isinstance(spec, FullAttentionSpec)
                    and not isinstance(spec, MLAAttentionSpec)
                ):
                    block_dims[name] = 1
                else:
                    block_dims[name] = 0

        configured = []
        configured_layers = set()
        for descriptor in getattr(self.kv_cache_config, "kv_cache_tensors", ()):
            if descriptor.layer_stride <= 0:
                continue
            storages = set()
            one_page_per_layer = True
            for name in descriptor.layers:
                regions = []
                for tensor in _flatten_kv_value(kv_caches[name]):
                    storages.add((tensor.device, tensor.untyped_storage().data_ptr()))
                    regions.extend(self._block_regions(tensor, num_blocks, block_dims.get(name)))
                if not regions:
                    raise ValueError(f"KV cache layer {name!r} has no tensors")
                base = min(offset for offset, _, _ in regions)
                stride = regions[0][1]
                one_page_per_layer &= all(
                    step == stride and offset - base + span <= stride for offset, step, span in regions
                )
            # Descriptor placement is usable only when the runtime really
            # shares storage and every component belongs to the same page grid.
            if len(storages) == 1 and one_page_per_layer:
                configured.append(descriptor)
                configured_layers.update(descriptor.layers)

        unique_caches = {}
        if configured:
            unique_caches.update(self._build_configured_block_views(kv_caches, num_blocks, configured, block_dims))
        runtime_caches = {name: value for name, value in kv_caches.items() if name not in configured_layers}
        runtime_views = self._build_runtime_block_views(runtime_caches, num_blocks, block_dims)
        for i, (key, tensor) in enumerate(runtime_views.items()):
            while key in unique_caches:
                key += ".alias"
            unique_caches[key] = tensor
        # Merge exact aliases only; overlapping grids with different block-ID
        # addressing cannot safely be copied together.
        pages = {}
        for key, tensor in unique_caches.items():
            identity = (tensor.device, tensor.untyped_storage().data_ptr(), tensor.storage_offset(), tensor.stride(0))
            if identity not in pages:
                pages[identity] = (key, tensor)
        unique_caches = dict(pages.values())
        intervals = sorted(
            (str(t.device), t.untyped_storage().data_ptr(), t.storage_offset(), t.storage_offset() + t.numel())
            for t in unique_caches.values()
        )
        for left, right in zip(intervals, intervals[1:]):
            if left[:2] == right[:2] and right[2] < left[3]:
                raise ValueError("KV page grids overlap with incompatible block addressing")

        per_tensor_bpb = [t.stride(0) * t.element_size() for t in unique_caches.values()]
        total_bytes_per_block = sum(per_tensor_bpb)
        self.num_cpu_blocks = max(1, self.cpu_capacity_bytes // total_bytes_per_block)
        logger.info(
            "SimpleCPUOffloadNPUWorker: %d unique NPU KV tensors, allocating %d CPU blocks (%.2f GB)",
            len(unique_caches),
            self.num_cpu_blocks,
            (self.num_cpu_blocks * total_bytes_per_block) / (1024**3),
        )

        pin_memory = is_pin_memory_available()
        if not pin_memory:
            logger.warning("Pinned memory not available; CPU offload throughput may be degraded on this host.")

        self.gpu_kv_caches = unique_caches
        self.cpu_kv_caches = {
            name: torch.zeros(
                (self.num_cpu_blocks,) + tuple(t.shape[1:]),
                dtype=t.dtype,
                device="cpu",
                pin_memory=pin_memory,
            )
            for name, t in unique_caches.items()
        }

        # Upstream creates these with the lowest CUDA priority so KV I/O
        # yields to compute on the default stream. ``torch.npu`` does
        # NOT expose ``Stream.priority_range()`` / a ``priority=`` kwarg
        # (``RuntimeError: NPU does not support Stream.priority_range()
        # currently``) and there is no equivalent torch_npu API today.
        # Use plain transfer streams — matches every other
        # ``torch.npu.Stream`` site in this repo. The transfers still
        # run off the default compute stream, so they overlap with the
        # forward pass; we only lose the explicit "always yield" hint,
        # which is a soft scheduling preference and not a correctness
        # requirement.
        self.load_stream = torch.npu.Stream()
        self.store_stream = torch.npu.Stream()
        self._backend.init(
            self.gpu_kv_caches,
            self.cpu_kv_caches,
            self.device,
            self.load_stream,
            self.store_stream,
        )

    def _build_configured_block_views(
        self,
        kv_caches: dict[str, torch.Tensor | tuple | list],
        num_blocks: int,
        descriptors=None,
        block_dims=None,
    ) -> dict[str, torch.Tensor]:
        """Expose every planned page, merging only actual page aliases.

        Inner views such as indexer K and scale share a padded page. Starting
        a full-page copy at the scale view would cross into the next block,
        so resolve the page base from descriptor placements before viewing it.
        """
        assert self.kv_cache_config is not None
        views: dict[str, torch.Tensor] = {}
        seen_pages: set[tuple[int, int, int]] = set()
        config = self.kv_cache_config
        if descriptors is not None:
            config = copy.copy(config)
            config.kv_cache_tensors = descriptors
        block_dims = block_dims or {}
        for page in reconstruct_shared_pages(config, kv_caches):
            layer_name, placement_offset = page.placements[0]
            tensor = min(_flatten_kv_value(kv_caches[layer_name]), key=lambda value: value.data_ptr())
            page_base = tensor.data_ptr() - placement_offset
            for name, offset in page.placements:
                view_base = min(value.data_ptr() for value in _flatten_kv_value(kv_caches[name])) - offset
                if view_base != page_base:
                    raise ValueError(f"KV page aliases have inconsistent backing addresses: {page.placements}")
            storage = tensor.untyped_storage()
            storage_offset = page_base - storage.data_ptr()
            page_size = page.block_stride
            if page_size <= 0 or storage_offset < 0 or storage_offset + num_blocks * page_size > storage.nbytes():
                raise ValueError(f"Configured KV page grid exceeds its backing allocation: {page.placements}")
            for name, _ in page.placements:
                for value in _flatten_kv_value(kv_caches[name]):
                    if value.untyped_storage().data_ptr() != storage.data_ptr():
                        raise ValueError("Configured KV page aliases have inconsistent backing storage")
                    runtime_block_dim = block_dims.get(name)
                    if runtime_block_dim is None:
                        if value.ndim >= 5 and value.shape[0] == 2 and value.shape[1] >= num_blocks and num_blocks <= 2:
                            raise ValueError("Ambiguous KV block axis requires the layer cache spec")
                        runtime_block_dim = 0 if value.shape[0] >= num_blocks else 1
                    if value.ndim <= runtime_block_dim:
                        raise ValueError(f"Cannot locate KV block axis in shape {tuple(value.shape)}")
                    for offset, stride, span in self._block_regions(value, num_blocks, runtime_block_dim):
                        # A scheduler page may contain several contiguous
                        # kernel pages when the attention backend splits a
                        # logical block (for example, 256 -> 128 tokens).
                        # ``create_kv_cache_views`` divides the runtime
                        # stride by that ratio, while the descriptor keeps
                        # the scheduler page size used for offload.
                        if stride <= 0 or page_size % stride:
                            raise ValueError("Configured KV page stride is incompatible with runtime backing")
                        kernel_pages_per_scheduler_page = page_size // stride
                        if value.shape[runtime_block_dim] < num_blocks * kernel_pages_per_scheduler_page:
                            raise ValueError("Configured KV page grid has insufficient runtime kernel blocks")
                        inner = offset - storage_offset
                        last_offset = offset + (num_blocks * kernel_pages_per_scheduler_page - 1) * stride
                        if inner < 0 or last_offset - storage_offset + span > num_blocks * page_size:
                            raise ValueError("Configured KV page grid disagrees with runtime backing")
            page_key = (storage.data_ptr(), storage_offset, page_size)
            if page_key in seen_pages:
                continue
            seen_pages.add(page_key)
            views[f"physical_page.{len(views)}"] = torch.empty(0, dtype=torch.int8, device=tensor.device).set_(
                storage, storage_offset, (num_blocks, page_size), (page_size, 1)
            )
        return views

    def wait_for_save(self) -> None:
        """Submit each store once, after the current NPU compute stream."""
        metadata = self._connector_metadata
        if metadata is not None and metadata.store_gpu_blocks and not self._store_submitted:
            # A fresh event cannot be re-recorded while a queued job still
            # depends on the previous step's compute boundary.
            compute_done = torch.npu.Event()
            compute_done.record(torch.npu.current_stream())
            self._store_compute_done = compute_done
            self._backend.launch_copy(
                metadata.store_gpu_blocks,
                metadata.store_cpu_blocks,
                is_store=True,
                event_idx=metadata.store_event,
                events_list=self._store_events,
                wait_event=compute_done,
            )
            self._store_submitted = True

    def get_finished(
        self,
        finished_req_ids: set[str],
    ) -> tuple[set[str] | None, set[str] | None]:
        # Current vLLM submits loads in start_load_kv and stores in
        # wait_for_save. Re-submitting here races page reuse and duplicates
        # events. Preserve the upstream reporting state machine.
        self._backend.check_error()
        return super().get_finished(finished_req_ids)

    def _poll_stream_events(self, is_store: bool) -> int:
        # Poll only events already published by the background copy thread.
        # Large CPU->NPU restores can keep aclrtMemcpyBatchAsync busy on the
        # copy thread for tens of seconds; draining submissions here stalls the
        # main DP/EP worker loop and causes asymmetric TP-rank timeouts.
        # Preemption flushes still drain host submissions in _flush_and_sync_all().
        self._backend.check_error()
        events = self._store_events if is_store else self._load_events
        hwm = self._store_hwm if is_store else self._load_hwm
        while events:
            event_idx, event = events[0]
            if not event.query():
                break
            self._backend.release_completed(is_store, event_idx)
            hwm = event_idx
            events.pop(0)
        if is_store:
            self._store_hwm = hwm
        else:
            self._load_hwm = hwm
        return hwm

    def _flush_and_sync_all(self) -> None:
        # A host-queued job may not have published its event yet. Drain that
        # queue before synchronizing, especially before preempted page reuse.
        self._backend.drain_submissions()
        for is_store, events in ((False, self._load_events), (True, self._store_events)):
            while events:
                event_idx, event = events[0]
                event.synchronize()
                self._backend.release_completed(is_store, event_idx)
                if is_store:
                    self._store_hwm = event_idx
                else:
                    self._load_hwm = event_idx
                events.pop(0)

    @staticmethod
    def _block_regions(tensor: torch.Tensor, num_blocks: int, block_dim=None):
        if num_blocks <= 0 or tensor.numel() == 0:
            raise ValueError("KV block views require nonempty tensors and positive block count")
        if block_dim is None:
            if tensor.ndim >= 5 and tensor.shape[0] == 2 and tensor.shape[1] >= num_blocks and num_blocks <= 2:
                raise ValueError("Ambiguous KV block axis requires the layer cache spec")
            block_dim = 0 if tensor.shape[0] >= num_blocks else 1
        if tensor.ndim <= block_dim or tensor.shape[block_dim] < num_blocks:
            raise ValueError(f"Cannot locate {num_blocks} KV blocks in shape {tuple(tensor.shape)}")
        el = tensor.element_size()
        stride = tensor.stride(block_dim) * el
        span = el + sum((tensor.shape[i] - 1) * tensor.stride(i) * el for i in range(block_dim + 1, tensor.ndim))
        if stride <= 0 or span > stride:
            raise ValueError("KV payload does not fit its block stride")
        count = tensor.shape[0] if block_dim == 1 else 1
        return [(tensor.storage_offset() * el + i * tensor.stride(0) * el, stride, span) for i in range(count)]

    @staticmethod
    def _byte_page_view(tensor, offset, stride, num_blocks):
        storage = tensor.untyped_storage()
        if offset < 0 or offset + num_blocks * stride > storage.nbytes():
            raise ValueError("Runtime KV page grid exceeds its backing allocation")
        return torch.empty(0, dtype=torch.int8, device=tensor.device).set_(
            storage, offset, (num_blocks, stride), (stride, 1)
        )

    @classmethod
    def _build_runtime_block_views(cls, kv_caches, num_blocks, block_dims):
        by_storage = {}
        for name, value in kv_caches.items():
            tensors = _flatten_kv_value(value)
            if not tensors:
                raise ValueError(f"KV cache layer {name!r} has no tensors")
            for sub_idx, tensor in enumerate(tensors):
                storage = tensor.untyped_storage()
                key = name if sub_idx == 0 else f"{name}.{sub_idx}"
                regions = cls._block_regions(tensor, num_blocks, block_dims.get(name))
                for i, (offset, stride, span) in enumerate(regions):
                    label = key if len(regions) == 1 else f"{key}.{i}"
                    by_storage.setdefault((tensor.device, storage.data_ptr(), stride), []).append(
                        (offset, span, tensor, label)
                    )
        views = {}
        for (_, _, stride), candidates in by_storage.items():
            candidates.sort(key=lambda item: item[0])
            grids = []
            for offset, span, tensor, label in candidates:
                if grids and offset - grids[-1][0] < stride:
                    if offset - grids[-1][0] + span > stride:
                        raise ValueError("KV aliases cross their physical page boundary")
                    continue
                grids.append((offset, tensor, label))
            for offset, tensor, label in grids:
                while label in views:
                    label += ".alias"
                views[label] = cls._byte_page_view(tensor, offset, stride, num_blocks)
        return views

    @classmethod
    def _build_block_views(cls, key, tensor, num_blocks):
        regions = cls._block_regions(tensor, num_blocks)
        return {
            key if len(regions) == 1 else f"{key}.{i}": cls._byte_page_view(tensor, offset, stride, num_blocks)
            for i, (offset, stride, _) in enumerate(regions)
        }
