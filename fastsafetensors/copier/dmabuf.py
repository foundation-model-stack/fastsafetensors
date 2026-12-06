# SPDX-License-Identifier: Apache-2.0
"""DMA-BUF copier: NVMe reads straight into device memory over io_uring.

The copier allocates the device memory for a shard, exports it as DMA-BUFs,
registers each DMA-BUF with io_uring as a fixed buffer bound to the
checkpoint's file descriptor, and issues ``READ_FIXED`` for the 4 KiB-aligned
superset of the tensor data. The NVMe controller writes into GPU memory
directly: no host memory carries the payload, and tensors are views into the
loaded memory exactly as with ``gds``, so no device-side copy follows except
for tensors larger than the registration cap (below).

The kernel limits the size of each registered DMA-BUF, and the ROCm exporter
exports the whole driver allocation that contains a pointer. A shard is
therefore loaded into *pieces*: each piece is its own runtime allocation of
at most the registration size (the cap), holding whole tensors. A tensor
larger than the cap gets a piece of its own size; it is read through staging
allocations of at most the cap and then copied device to device. That copy is
the only extra traffic the cap costs.

The io_uring DMA-BUF series queued for Linux 7.4 accepts DMA-BUFs up to
4 GiB. The cap is ``DMABUF_REGISTER_MAX_BYTES`` (4 GiB - 2 MiB), which loads
a typical shard as one piece, unless ``FASTSAFETENSORS_DMABUF_REGISTER_BYTES``
sets another.

Export and registration take whole system pages. Each allocation therefore
starts its reads at a page boundary and registers whole pages, so a host
with 64 KiB pages, as many arm64 servers use, registers 64 KiB multiples.

The kernel sets up DMA-BUF I/O for the checkpoint's file descriptor when the
buffer is registered, not when it is read. A file whose file system or
device has no DMA-BUF I/O support, NFS for example, is therefore refused at
registration with ``EOPNOTSUPP``. The copier then reads that file with
``nogds`` before any read is issued. A read can still fail later: the ext4
support under review returns ``EOPNOTSUPP`` for a read of a hole in a sparse
file, and such a failure fails the load with a message that names the error.

Before the loader allocates anything, the copier checks that the kernel
supports DMA-BUF registration at all. It registers an invalid DMA-BUF fd: a
kernel with the series refuses the fd with ``EBADF``, and a kernel without
it refuses the request with ``EINVAL``. The loader then selects ``nogds``.

Requirements:

- a kernel with io_uring DMA-BUF registered buffers (the series queued for
  Linux 7.4) and the checkpoint on a raw block device on PCIe NVMe, opened
  with ``O_DIRECT``. Reading ext4 or XFS files needs file system support for
  DMA-BUF direct I/O, which is not upstream yet;
- a DMA-BUF exporter for the device allocation:
  ``hsa_amd_portable_export_dmabuf`` on ROCm, or
  ``cuMemGetHandleForAddressRange`` on an NVIDIA GPU whose driver reports
  ``CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED``. Data-center GPUs with the open
  kernel modules report it. GeForce GPUs report 0, even with the open
  modules and resizable BAR, and the export fails with
  ``CUDA_ERROR_NOT_SUPPORTED``. GPUs older than Turing report 0 as well:
  the open modules do not support them. The copier reads the attribute
  when the loader is built and selects ``nogds`` with that reason.

On NVIDIA the copier allocates, selects the device and copies through the
CUDA driver API in ``libcuda.so.1``, which every driver installs under that
name, so it needs no unversioned ``libcudart.so`` and cannot open a second
CUDA runtime next to the framework's. On ROCm it calls the HIP runtime.

On a CPU device the same code registers ordinary host memory, which keeps the
submission path testable without a GPU.

Environment variables:

- ``FASTSAFETENSORS_USE_DMABUF=1``: select this copier for a GPU loader that
  passes neither ``copier_type`` nor ``use_fgds`` (vLLM's
  ``--load-format fastsafetensors``, for example), in place of its ``nogds``
  choice. Where this copier cannot run, that choice stands.
- ``FASTSAFETENSORS_DMABUF_IO_BYTES``: bytes per ``READ_FIXED`` (default 64 MiB).
- ``FASTSAFETENSORS_DMABUF_QUEUE_DEPTH``: reads kept in flight (default 128).
- ``FASTSAFETENSORS_DMABUF_DEVICE_BYTES``: bytes kept in flight per file
  system device (default 512 MiB). Reads of the files on one device are
  issued in order, so a drive reads one file after another instead of
  several at once.
- ``FASTSAFETENSORS_DMABUF_REGISTER_BYTES``: per-registration cap (default
  4 GiB - 2 MiB). Early versions of the kernel series refuse more than
  1 GiB (1073741824).
- ``FASTSAFETENSORS_DMABUF_STRICT=1``: fail instead of falling back to the
  ``nogds`` copier when the ring, the export or the file setup is refused.
- ``FASTSAFETENSORS_DMABUF_ALIGN``: alignment in bytes, a power of two up to
  4096, for the start of the tensor data. Default 1: no move. See below.

Alignment. O_DIRECT and NVMe DMA need the file offset and the destination
address of each read to be 4 KiB aligned, so the reads place file offset
``x`` at a device address congruent to ``x`` modulo 4 KiB. The tensor data
therefore starts at ``header_length`` modulo 4 KiB, the same position it has
in the file. The safetensors library pads the header to a multiple of 8
bytes, so the data is 8-byte aligned, as it is when the file is mapped with
mmap, but often not 16-byte aligned.

What the caller does with the tensors decides whether that matters:

- A caller that copies each tensor into storage of its own (vLLM's weight
  loaders, and any engine that loads through ``load_weights``) gains nothing
  from a better-aligned source. The default therefore moves nothing. On a
  25 GiB checkpoint loaded the way vLLM loads it, the copier took 3.94-3.97 s
  with no move, 3.99-4.05 s with a 16-byte move and 4.13-4.17 s with a
  4096-byte move.
- A caller that computes on the loaded tensors in place (a mixture-of-experts
  loader that swaps expert weights without a second copy) can need a
  page-aligned data section. On a Radeon Pro W7900 a fused MoE Triton kernel
  ran at 4.81 ms on data at byte 280 of a page, 3.11 ms after a 16-byte move
  and 2.26 ms after a 4096-byte move, the same as on a fresh allocation.
  Such a caller should load files whose data section already starts on a
  4096-byte boundary (pad the header when writing them; then nothing moves),
  or ask for an alignment of 4096 so that a file that is not padded is
  moved instead of silently running slower. A loader's copiers take it from
  ``FASTSAFETENSORS_DMABUF_ALIGN``; code that builds a copier itself passes
  ``align`` or calls ``set_align``.

When an alignment above 1 is set and the data section is not on it, the
copier moves each piece's bytes inside its own allocation after the reads
complete, so the first byte of the tensor data lands on the alignment; each
tensor is then aligned as its offset in the data section allows. The move
cost 6-8 ms per GB in the load measured below. ``wait_io(noalign=True)`` skips the move
whatever the setting. The ``gds`` copier, by contrast, always moves to the
device pointer alignment (16 bytes with PyTorch).

Reads in flight. A loader that asks for tensor readiness
(``ParallelLoader`` with its default ``overlap_io=True``) gets the views as
soon as the reads are queued, and each tensor waits only for the reads that
cover it. The loader can then queue the next file's reads while the current
file is consumed, so files on different drives are read at the same time
even with one file per batch. A load that needs work after its reads (a
tensor staged above the registration cap, or an alignment move) waits for
all of its reads before it returns the views. Each tensor request also
collects the reads that have finished, so the reads of the next file, held
back so that its drive reads one file after another, keep being issued
while the current file is consumed.

Memory reuse. ``ParallelLoader`` frees a file's memory when the consumer is
done with its tensors and allocates the next file's memory soon after. The
device's memory counter keeps counting freed memory for tens of
milliseconds, so without reuse it reports a third file's memory for that
time. The copiers of one loader therefore share a ``DedicatedPool``: memory a copier
allocated goes back to the pool when it is freed, and the next allocation
that fits reuses it. The pool frees what it holds when the loader is
closed.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import os
import platform
import threading
import warnings
import weakref
from bisect import bisect_right
from operator import itemgetter
from typing import (
    Callable,
    ContextManager,
    Dict,
    List,
    Optional,
    Set,
    Tuple,
)

from .. import cpp as fstcpp
from ..allocation import SharedDeviceAllocation
from ..common import SafeTensorsMetadata, init_logger, is_gpu_found, is_odirect_enabled
from ..frameworks import FrameworkOpBase, TensorBase
from ..io_uring_dmabuf import (
    DMABUF_REGISTER_MAX_BYTES,
    DedicatedPool,
    IoUring,
    RegisteredRegion,
    cuda_dmabuf_supported,
    dedicated_malloc,
    device_memcpy,
    device_scope,
    page_size,
    probe_dmabuf_registration,
    register_destination,
    release_dedicated,
    release_regions,
)
from ..st_types import Device, DeviceType, DType
from .base import (
    CopierInterface,
    load_library_func,
    validated_byte_ranges,
    validated_chunk_allocation_size,
)
from .nogds import new_nogds_file_copier
from .registry import CopierConstructFunc, register_copier_constructor

logger = init_logger(__name__)

ALIGN = 4096
_DEFAULT_IO_BYTES = 64 << 20
_DEFAULT_QUEUE_DEPTH = 128
_DEFAULT_DEVICE_BYTES = 512 << 20
# Largest temporary buffer for the alignment move (see _move).
_MOVE_CHUNK_BYTES = 64 << 20
_warned_fallback = False
_read_end = itemgetter(1)


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    value = int(raw)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def strict_mode() -> bool:
    return os.environ.get("FASTSAFETENSORS_DMABUF_STRICT", "0") == "1"


def _check_align(align: int) -> None:
    if align < 1 or align > ALIGN or align & (align - 1):
        raise ValueError(
            f"dmabuf alignment must be a power of two from 1 to {ALIGN}, got {align}"
        )


def _round_down(x: int) -> int:
    return x - x % ALIGN


def _round_up(x: int) -> int:
    return (x + ALIGN - 1) // ALIGN * ALIGN


class _SetupRefused(Exception):
    """Export, registration or file setup was refused; nogds can still run."""


class _Piece:
    """One runtime allocation holding whole tensors of a shard."""

    __slots__ = (
        "file_lo",
        "file_hi",
        "names",
        "oversize",
        "gbuf",
        "pad",
        "regions",
        "shift",
        "staging",
    )

    def __init__(self, file_lo: int, file_hi: int):
        self.file_lo = file_lo  # aligned file offset of the first byte read
        self.file_hi = file_hi  # aligned end
        self.names: Set[str] = set()
        self.oversize = False
        self.gbuf: Optional[fstcpp.gds_device_buffer] = None
        self.pad = 0  # bytes between the allocation base and the I/O start
        # bytes the alignment move displaced the data by (negative: down)
        self.shift = 0
        self.regions: List[RegisteredRegion] = []
        # (gbuf, pad, file_off, length, regions) staging buffers of an
        # oversize piece; copied into gbuf after completion
        self.staging: List[Tuple[fstcpp.gds_device_buffer, int, int, int, List]] = []

    @property
    def span(self) -> int:
        return self.file_hi - self.file_lo

    def dest(self) -> int:
        assert self.gbuf is not None
        return self.gbuf.get_base_address() + self.pad


class DmabufFileCopier(CopierInterface):
    def __init__(
        self,
        metadata: SafeTensorsMetadata,
        device: Device,
        ring: IoUring,
        framework: FrameworkOpBase,
        io_bytes: int = _DEFAULT_IO_BYTES,
        queue_depth: int = _DEFAULT_QUEUE_DEPTH,
        register_bytes: Optional[int] = None,
        fallback_cache: Optional[List[CopierConstructFunc]] = None,
        nogds_options: Optional[Dict] = None,
        align: Optional[int] = None,
        pool: Optional[DedicatedPool] = None,
    ):
        self.framework = framework
        self.metadata = metadata
        self.device = device
        self.ring = ring
        self.io_bytes = _round_down(max(io_bytes, ALIGN))
        self.queue_depth = max(1, queue_depth)
        self._pool = pool
        # Allocations start their reads at, and register, whole pages.
        self.granule = max(ALIGN, page_size())
        if register_bytes is None:
            register_bytes = DMABUF_REGISTER_MAX_BYTES
        register_bytes = max(register_bytes, 2 * self.granule)
        self.register_bytes = register_bytes - register_bytes % self.granule
        self.is_device = device.type in (DeviceType.CUDA, DeviceType.GPU)
        self.is_hip = bool(fstcpp.is_hip_found()) if self.is_device else False
        self.fd = -1
        # The file system device: reads of one device form one ring stream.
        self._stream: Optional[int] = None
        self.pieces: List[_Piece] = []
        self.reqs: List[Tuple[int, int, int]] = []  # (user_data, file_off, length)
        self.byte_ranges: Optional[List[Tuple[int, int]]] = None
        self._chunk_names: Optional[Set[str]] = None
        self._chunk_allocation_size: Optional[int] = None
        self._fallback: Optional[CopierInterface] = None
        self._fallback_cache = fallback_cache
        # The loader's nogds options (bounce buffer, threads, NUMA), so a file
        # that falls back reads as the nogds copier would have read it.
        self._nogds_options = nogds_options or {}
        self.staging_copy_bytes = 0
        # 1 moves nothing; see "Alignment" in the module docstring.
        if align is None:
            align = 1
        _check_align(align)
        self.align = align
        self.align_move_bytes = 0
        # Tensor readiness (see "Reads in flight" in the module docstring).
        self._readiness = False
        # The views were returned while reads may still be in flight.
        self._views_inflight = False
        # Serializes wait_tensor and finish_io, which can run on two threads.
        self._wait_lock = threading.Lock()
        # (file_off, end, user_data) of every read, in file order.
        self._read_index: List[Tuple[int, int, int]] = []
        # Results of reads that wait_tensor has already collected.
        self._results: Dict[int, int] = {}
        self._piece_of: Dict[str, _Piece] = {}

    # -- range selection ----------------------------------------------------

    def set_byte_ranges(self, byte_ranges: Optional[List[Tuple[int, int]]]) -> None:
        self.byte_ranges = validated_byte_ranges(self.metadata, byte_ranges)

    def set_chunk(
        self,
        byte_ranges: List[Tuple[int, int]],
        names: Set[str],
        allocation_size: Optional[int] = None,
    ) -> None:
        checked = validated_byte_ranges(self.metadata, byte_ranges)
        assert checked is not None
        self.byte_ranges = checked
        self._chunk_names = names
        self._chunk_allocation_size = validated_chunk_allocation_size(
            checked, allocation_size
        )

    @classmethod
    def chunk_transient_multiplier(cls, paths: List[str]) -> int:
        # Oversize tensors are staged once more; whole-tensor pieces are not.
        return 2

    @classmethod
    def chunk_device_overhead(cls, paths: List[str]) -> int:
        return 3 * max(ALIGN, page_size())

    @classmethod
    def fixed_device_overhead(cls, paths: List[str]) -> int:
        return 0

    # -- fallback -----------------------------------------------------------

    def _new_nogds(self) -> CopierConstructFunc:
        return new_nogds_file_copier(
            self.device, framework=self.framework, **self._nogds_options
        )

    def _use_fallback(self, reason: str) -> CopierInterface:
        global _warned_fallback
        if strict_mode():
            raise RuntimeError(f"dmabuf copier: {reason}")
        if not _warned_fallback:
            _warned_fallback = True
            logger.warning(
                "dmabuf copier unavailable (%s); falling back to nogds", reason
            )
        if self._fallback_cache is not None:
            if not self._fallback_cache:
                self._fallback_cache.append(self._new_nogds())
            fallback = self._fallback_cache[0](
                self.metadata, self.device, self.framework
            )
        else:
            fallback = self._new_nogds()(self.metadata, self.device, self.framework)
        if self._chunk_names is not None:
            assert self.byte_ranges is not None
            fallback.set_chunk(
                self.byte_ranges, self._chunk_names, self._chunk_allocation_size
            )
        else:
            fallback.set_byte_ranges(self.byte_ranges)
        if self._readiness and not fallback.enable_tensor_readiness():
            raise RuntimeError("dmabuf fallback does not support tensor readiness")
        self._fallback = fallback
        return fallback

    # -- planning -----------------------------------------------------------

    def _selected_tensors(self) -> List[Tuple[int, int, str]]:
        """``(start, end, name)`` in file order for the tensors to load."""
        header_length = self.metadata.header_length
        out = []
        for name, frame in self.metadata.tensors.items():
            start = header_length + frame.data_offsets[0]
            end = header_length + frame.data_offsets[1]
            if self._chunk_names is not None:
                if name not in self._chunk_names:
                    continue
            elif self.byte_ranges is not None and start < end:
                covered = start
                for lo, hi in self.byte_ranges:
                    if lo <= covered < hi:
                        covered = min(end, hi)
                        if covered == end:
                            break
                if covered != end:
                    continue
            out.append((start, end, name))
        out.sort()
        return out

    def _plan_pieces(self) -> List[_Piece]:
        # allocation = span rounded up to the granule + one granule of pad
        cap_span = self.register_bytes - self.granule
        pieces: List[_Piece] = []
        zero_len: List[Tuple[int, str]] = []
        cur: Optional[_Piece] = None
        for start, end, name in self._selected_tensors():
            if start == end:
                zero_len.append((start, name))
                continue
            lo, hi = _round_down(start), _round_up(end)
            if cur is not None and hi - cur.file_lo <= cap_span:
                cur.file_hi = max(cur.file_hi, hi)
                cur.names.add(name)
                continue
            cur = _Piece(lo, hi)
            cur.names.add(name)
            cur.oversize = hi - lo > cap_span
            pieces.append(cur)
        for start, name in zero_len:
            for piece in pieces:
                if piece.file_lo <= start <= piece.file_hi:
                    piece.names.add(name)
                    break
            else:
                if pieces:
                    # A zero-length view needs no bytes; place it at the
                    # first piece's start so its offset stays in bounds.
                    pieces[0].names.add(name)
        if (
            self._chunk_allocation_size is not None
            and len(pieces) == 1
            and not pieces[0].oversize
        ):
            want = _round_up(self._chunk_allocation_size)
            if want <= cap_span:
                pieces[0].file_hi = max(pieces[0].file_hi, pieces[0].file_lo + want)
        return pieces

    def _runs_in(self, piece: _Piece) -> List[Tuple[int, int]]:
        """Aligned file ranges to read for ``piece``."""
        if self.byte_ranges is None:
            runs = [
                (piece.file_lo, min(piece.file_hi, _round_up(self.metadata.size_bytes)))
            ]
        else:
            runs = []
            for lo, hi in self.byte_ranges:
                lo, hi = max(_round_down(lo), piece.file_lo), min(
                    _round_up(hi), piece.file_hi
                )
                if hi <= lo:
                    continue
                if runs and lo <= runs[-1][1]:
                    runs[-1] = (runs[-1][0], max(runs[-1][1], hi))
                else:
                    runs.append((lo, hi))
        return runs

    # -- allocation ---------------------------------------------------------

    def _alloc(
        self, length: int, registered: bool = True, reuse: bool = True
    ) -> Tuple[fstcpp.gds_device_buffer, int]:
        """Allocate ``length`` plus one granule; return the buffer and the pad.

        The pad puts the start of the reads on a granule boundary, and the
        whole granules from there hold ``length``. Memory to be registered
        must not exceed the registration cap: the ROCm exporter exports the
        whole allocation, so reused memory must fit under the cap too.
        """
        total = self._granules(length) + self.granule
        if self.is_device:
            if self._pool is not None and reuse:
                limit = self.register_bytes if registered else None
                ptr = self._pool.malloc(total, self.is_hip, limit)
            else:
                ptr = dedicated_malloc(total, self.is_hip)
            gbuf = fstcpp.gds_device_buffer(ptr, total, True)
            self.framework.mem_used += total
        else:
            gbuf = self.framework.alloc_tensor_memory(total, self.device)
        pad = (-gbuf.get_base_address()) % self.granule
        return gbuf, pad

    def _granules(self, length: int) -> int:
        return -(-length // self.granule) * self.granule

    def _free(self, gbuf: fstcpp.gds_device_buffer) -> None:
        self.framework.free_tensor_memory(gbuf, self.device)

    def _on_device(self) -> ContextManager[None]:
        """Run allocation, export and device copies on the target device.

        A device without an index means the thread's current device; on
        NVIDIA the scope still makes a context current for the whole load.
        """
        if not self.is_device:
            return contextlib.nullcontext()
        return device_scope(self.device.index, self.is_hip)

    # -- submission ---------------------------------------------------------

    def _queue_reads(
        self, runs: List[Tuple[int, int]], dest_base: int, file_base: int, regions
    ) -> None:
        """Queue reads of ``runs``, file offset ``file_base`` at ``dest_base``."""
        region_idx = 0
        for start, end in runs:
            count = start
            while count < end:
                dest = dest_base + (count - file_base)
                while regions[region_idx].dev_end <= dest:
                    region_idx += 1
                region = regions[region_idx]
                req_len = min(end - count, self.io_bytes, region.dev_end - dest)
                user_data = self.ring.read_fixed(
                    self.fd,
                    count,
                    region.slot,
                    region.buf_off + (dest - region.dev_start),
                    req_len,
                    stream=self._stream,
                )
                self.reqs.append((user_data, count, req_len))
                count += req_len

    def _register(self, dest: int, length: int) -> List[RegisteredRegion]:
        try:
            return register_destination(
                self.ring,
                dest,
                self._granules(length),
                self.fd,
                self.is_device,
                self.is_hip,
                max_bytes=self.register_bytes,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            if isinstance(exc, OSError) and exc.errno == errno.EOPNOTSUPP:
                raise _SetupRefused(
                    f"{exc}: the file system or block device under "
                    f"{self.metadata.src} has no DMA-BUF I/O support"
                ) from exc
            raise _SetupRefused(str(exc)) from exc

    def _submit_piece(self, piece: _Piece) -> None:
        runs = self._runs_in(piece)
        if not piece.oversize:
            piece.regions = self._register(piece.dest(), piece.span)
            self._queue_reads(runs, piece.dest(), piece.file_lo, piece.regions)
            return
        # Oversize: stage through registered allocations of at most the cap.
        stage_span = self.register_bytes - self.granule
        for lo, hi in runs:
            off = lo
            while off < hi:
                n = min(stage_span, hi - off)
                sbuf, spad = self._alloc(n)
                try:
                    regions = self._register(sbuf.get_base_address() + spad, n)
                except BaseException:
                    self._free(sbuf)
                    raise
                piece.staging.append((sbuf, spad, off, n, regions))
                self._queue_reads(
                    [(off, off + n)], sbuf.get_base_address() + spad, off, regions
                )
                off += n

    def submit_io(
        self, use_buf_register: bool, max_copy_block_size: int
    ) -> fstcpp.gds_device_buffer:
        if max_copy_block_size <= 0:
            raise ValueError("max_copy_block_size must be positive")
        if self.is_device and not is_gpu_found():
            return self._use_fallback("GPU runtime library not found").submit_io(
                use_buf_register, max_copy_block_size
            )
        direct = is_odirect_enabled(self.metadata.src)
        if self.is_device and not direct:
            return self._use_fallback(
                f"{self.metadata.src} is not eligible for O_DIRECT"
            ).submit_io(use_buf_register, max_copy_block_size)
        flags = os.O_RDONLY | (os.O_DIRECT if direct else 0)
        try:
            self.fd = os.open(self.metadata.src, flags)
        except OSError as exc:
            if direct and exc.errno == errno.EINVAL:
                return self._use_fallback(
                    f"{self.metadata.src}: filesystem rejected O_DIRECT"
                ).submit_io(use_buf_register, max_copy_block_size)
            raise
        self._stream = os.fstat(self.fd).st_dev
        self.io_bytes = min(self.io_bytes, _round_down(max(max_copy_block_size, ALIGN)))
        with self._on_device():
            return self._submit_pieces(use_buf_register, max_copy_block_size)

    def _submit_pieces(
        self, use_buf_register: bool, max_copy_block_size: int
    ) -> fstcpp.gds_device_buffer:
        pieces = self._plan_pieces()
        if not pieces:
            # Nothing selected: hand back one page so the factory has a
            # buffer. It would not reuse idle memory, so leave the pool alone.
            gbuf, pad = self._alloc(0, reuse=False)
            empty = _Piece(_round_down(self.metadata.header_length), 0)
            empty.file_hi = empty.file_lo
            empty.gbuf, empty.pad = gbuf, pad
            # Zero-length tensors need no bytes, but they are selected.
            empty.names = {name for start, end, name in self._selected_tensors()}
            self.pieces = [empty]
            os.close(self.fd)
            self.fd = -1
            return gbuf
        try:
            for piece in pieces:
                piece.gbuf, piece.pad = self._alloc(piece.span, not piece.oversize)
                self.pieces.append(piece)
                self._submit_piece(piece)
            self.ring.submit()
        except _SetupRefused as exc:
            self._abort()
            return self._use_fallback(str(exc)).submit_io(
                use_buf_register, max_copy_block_size
            )
        except BaseException:
            self._abort()
            raise
        first = self.pieces[0].gbuf
        assert first is not None
        return first

    def _abort(self) -> None:
        """Drain, release and free everything; used before a retry or re-raise."""
        drained = False
        try:
            failed = False
            for user_data, _off, _length in self.reqs:
                try:
                    self.ring.wait(user_data)
                except Exception:
                    failed = True
            drained = not failed
        finally:
            if not drained:
                self._keep_from_pool()
            self.reqs.clear()
            self._release_registrations()
            for piece in self.pieces:
                for sbuf, *_ in piece.staging:
                    self._free(sbuf)
                piece.staging.clear()
                if piece.gbuf is not None:
                    self._free(piece.gbuf)
                    piece.gbuf = None
            self.pieces.clear()

    def _release_registrations(self) -> Optional[Exception]:
        error: Optional[Exception] = None
        for piece in self.pieces:
            err = release_regions(self.ring, piece.regions)
            error = error or err
            for _sbuf, _spad, _off, _n, regions in piece.staging:
                err = release_regions(self.ring, regions)
                error = error or err
        if self.fd >= 0:
            try:
                os.close(self.fd)
            except OSError as exc:
                error = error or exc
            self.fd = -1
        return error

    # -- completion ---------------------------------------------------------

    def _read_failure(self, off: int, length: int, res: int) -> Optional[str]:
        needed = max(0, min(self.metadata.size_bytes, off + length) - off)
        if res < 0:
            return f"offset={off} len={length}: {os.strerror(-res)} (errno {-res})"
        if res < needed:
            return f"offset={off} len={length}: short read {res} < {needed}"
        return None

    def finish_io(self) -> None:
        if self._fallback is not None:
            try:
                self._fallback.finish_io()
            finally:
                self._fallback = None
            return
        if not self._readiness:
            self._finish_reads()
            return
        with self._wait_lock:
            try:
                self._finish_reads()
            finally:
                # wait_io, which takes the pieces in the blocking path, does
                # not follow; the views own them once prepare_tensors ran.
                pieces, self.pieces = self.pieces, []
                if not self._views_inflight:
                    # The loader failed before prepare_tensors; the first
                    # piece is its buffer, the others belong to nobody.
                    for piece in pieces[1:]:
                        if piece.gbuf is not None:
                            self._free(piece.gbuf)
                            piece.gbuf = None
                self._views_inflight = False
                self._read_index = []
                self._results.clear()
                self._piece_of = {}

    def _finish_reads(self) -> None:
        failures: List[str] = []
        try:
            for user_data, off, length in self.reqs:
                if user_data in self._results:
                    res = self._results.pop(user_data)
                else:
                    res = self.ring.wait(user_data)
                failure = self._read_failure(off, length, res)
                if failure is not None:
                    failures.append(failure)
        except BaseException:
            self._keep_from_pool()
            raise
        finally:
            self.reqs.clear()
            error = self._release_registrations()
        if failures:
            hint = ""
            if any("errno 95" in f for f in failures):
                hint = (
                    " (EOPNOTSUPP: the file system or device has no DMA-BUF "
                    "io_uring support; see docs/overview.md for the kernel "
                    "and file system requirements)"
                )
            self._free_staging()
            raise RuntimeError(
                f"dmabuf copier: {len(failures)} read(s) failed on "
                f"{self.metadata.src}{hint}: {failures[:4]}"
            )
        # Oversize pieces: gather the staged bytes into their final allocation.
        try:
            for piece in self.pieces:
                for sbuf, spad, off, n, _regions in piece.staging:
                    dst = piece.dest() + (off - piece.file_lo)
                    src = sbuf.get_base_address() + spad
                    if self.is_device:
                        with self._on_device():
                            device_memcpy(dst, src, n, self.is_hip)
                    else:
                        ctypes.memmove(dst, src, n)
                    self.staging_copy_bytes += n
        finally:
            self._free_staging()
        if error is not None:
            raise error

    def _free_staging(self) -> None:
        for piece in self.pieces:
            for sbuf, *_ in piece.staging:
                self._free(sbuf)
            piece.staging.clear()

    # -- alignment ----------------------------------------------------------

    def set_align(self, align: int) -> None:
        """Set the alignment of the tensor data for the next ``wait_io``.

        A caller that computes on the loaded tensors in place sets 4096, so
        that a file whose data section is not page-aligned is moved rather
        than used slowly; a page-aligned file moves nothing.
        """
        _check_align(align)
        self.align = align

    def _move(self, dst: int, src: int, n: int) -> None:
        """Copy ``n`` bytes from ``src`` to ``dst``; the ranges may overlap.

        A device-to-device copy between overlapping ranges is undefined, so
        the bytes go through a temporary buffer, chunk by chunk, in the
        order that never reads a byte already overwritten.
        """
        if not self.is_device:
            ctypes.memmove(dst, src, n)
            return
        chunk = min(n, _MOVE_CHUNK_BYTES)
        with self._on_device():
            tmp = dedicated_malloc(chunk, self.is_hip)
            try:
                offsets = range(0, n, chunk)
                for off in reversed(offsets) if dst > src else offsets:
                    length = min(chunk, n - off)
                    device_memcpy(tmp, src + off, length, self.is_hip)
                    device_memcpy(dst + off, tmp, length, self.is_hip)
            finally:
                release_dedicated(tmp)

    def _align_pieces(self, pieces: List[_Piece]) -> None:
        """Move each piece's tensor bytes so the data section is aligned.

        The reads put file offset ``x`` at an address congruent to ``x``
        modulo 4 KiB (see the module docstring). Displacing a piece's bytes
        by ``shift``, with ``header_length + shift`` a multiple of
        ``self.align``, puts every tensor at an address congruent to its
        offset in the data section. The move goes down when the bytes below
        the first tensor allow it and up otherwise. Every allocation has a
        granule (at least 4 KiB) more than the span it reads, so one of the
        two always fits.
        """
        miss = self.metadata.header_length % self.align
        if miss == 0:
            return
        header_length = self.metadata.header_length
        for piece in pieces:
            used = [
                (header_length + f.data_offsets[0], header_length + f.data_offsets[1])
                for name, f in self.metadata.tensors.items()
                if name in piece.names and f.data_offsets[0] < f.data_offsets[1]
            ]
            if not used or piece.gbuf is None:
                continue
            lo = min(a for a, _ in used)
            hi = max(b for _, b in used)
            base = piece.gbuf.get_base_address()
            end = base + piece.gbuf.get_length()
            src = piece.dest() + (lo - piece.file_lo)
            if src - miss >= base:
                shift = -miss
            else:
                shift = self.align - miss
                assert src + (hi - lo) + shift <= end, "no room to align"
            self._move(src + shift, src, hi - lo)
            piece.shift = shift
            self.align_move_bytes += hi - lo

    def wait_io(
        self,
        gbuf: fstcpp.gds_device_buffer,
        dtype: DType = DType.AUTO,
        noalign: bool = False,
        owner: Optional[SharedDeviceAllocation] = None,
    ) -> Dict[str, TensorBase]:
        if self._fallback is not None:
            fallback_tensors = self._fallback.wait_io(
                gbuf, dtype=dtype, noalign=noalign, owner=owner
            )
            self._fallback = None
            return fallback_tensors
        self._finish_reads()
        pieces, self.pieces = self.pieces, []
        return self._tensors_from(pieces, gbuf, dtype, noalign, owner)

    def _tensors_from(
        self,
        pieces: List[_Piece],
        gbuf: fstcpp.gds_device_buffer,
        dtype: DType,
        noalign: bool,
        owner: Optional[SharedDeviceAllocation],
        drain: Optional[Callable[[], None]] = None,
    ) -> Dict[str, TensorBase]:
        """Build the views of ``pieces``; ``drain`` waits for reads in flight."""
        if not pieces:
            return {}
        assert pieces[0].gbuf is gbuf
        extras = pieces[1:]
        if owner is None and extras:
            for piece in extras:
                assert piece.gbuf is not None
                self._free(piece.gbuf)
            if noalign:
                # Factory cleanup after a failure elsewhere: nothing to build.
                return {}
            raise RuntimeError(
                "dmabuf copier: borrowed_tensors needs a single-piece load; "
                f"{self.metadata.src} needs {len(pieces)} pieces under the "
                f"{self.register_bytes} byte registration cap"
            )
        if not noalign:
            try:
                self._align_pieces(pieces)
            except BaseException:
                # The factory owns the first piece; free the others here.
                for piece in extras:
                    assert piece.gbuf is not None
                    self._free(piece.gbuf)
                raise
        tensors: Dict[str, TensorBase] = {}
        for index, piece in enumerate(pieces):
            piece_buf = piece.gbuf
            assert piece_buf is not None
            extra_owner = (
                None
                if index == 0
                else SharedDeviceAllocation(piece_buf, self.framework, self.device)
            )
            try:
                tensors.update(
                    self.metadata._get_tensors(
                        piece_buf,
                        self.device,
                        piece.file_lo - piece.pad - piece.shift,
                        dtype=dtype,
                        names=piece.names,
                        owner=owner if extra_owner is None else extra_owner,
                    )
                )
            except BaseException:
                if drain is not None:
                    # Reads may still write into these pieces; wait for them
                    # before any piece is released.
                    drain()
                # Nobody owns the pieces not yet viewed; free them.
                for later in pieces[index + 1 :]:
                    if later.gbuf is not None:
                        self._free(later.gbuf)
                        later.gbuf = None
                raise
            finally:
                if extra_owner is not None:
                    # Tensors hold their own references; drop the copier's.
                    extra_owner.release()
        return tensors

    # -- tensor readiness ---------------------------------------------------

    def enable_tensor_readiness(self) -> bool:
        self._readiness = True
        return True

    def _needs_blocking_wait(self, owner: Optional[SharedDeviceAllocation]) -> bool:
        """Whether the views must wait for every read before they exist."""
        if any(piece.staging for piece in self.pieces):
            return True  # staged bytes are copied after the reads complete
        if self.align > 1 and self.metadata.header_length % self.align:
            return True  # the alignment move runs after the reads complete
        # Borrowed views need one piece; wait_io frees the others and raises.
        return owner is None and len(self.pieces) > 1

    def prepare_tensors(
        self,
        gbuf: fstcpp.gds_device_buffer,
        owner: Optional[SharedDeviceAllocation] = None,
    ) -> Dict[str, TensorBase]:
        if self._fallback is not None:
            return self._fallback.prepare_tensors(gbuf, owner=owner)
        if self._needs_blocking_wait(owner):
            return self.wait_io(gbuf, owner=owner)
        self._read_index = sorted(
            (off, off + length, user_data) for user_data, off, length in self.reqs
        )
        self._piece_of = {name: piece for piece in self.pieces for name in piece.names}
        self._views_inflight = True
        try:
            return self._tensors_from(
                list(self.pieces),
                gbuf,
                DType.AUTO,
                noalign=True,
                owner=owner,
                drain=self._drain_reads,
            )
        except BaseException:
            # Drain before the views' memory can be released.
            self._drain_reads()
            raise

    def _drain_reads(self) -> None:
        """Wait for every read; keep the results for ``finish_io``."""
        failed = False
        try:
            for user_data, _off, _length in self.reqs:
                if user_data not in self._results:
                    try:
                        self._results[user_data] = self.ring.wait(user_data)
                    except Exception:
                        failed = True
        except BaseException:
            failed = True
            raise
        finally:
            if failed:
                self._keep_from_pool()

    def _keep_from_pool(self) -> None:
        """Send this load's memory to the driver when freed, not to the pool.

        A read the copier could not wait for may still write into it.
        """
        if self._pool is None:
            return
        for piece in self.pieces:
            for gbuf in [piece.gbuf] + [sbuf for sbuf, *_ in piece.staging]:
                if gbuf is not None:
                    self._pool.forget(gbuf.get_base_address())

    def wait_tensor(self, name: str) -> None:
        if self._fallback is not None:
            self._fallback.wait_tensor(name)
            return
        frame = self.metadata.tensors[name]
        start = self.metadata.header_length + frame.data_offsets[0]
        end = self.metadata.header_length + frame.data_offsets[1]
        with self._wait_lock:
            if not self._views_inflight:
                return  # the blocking path already waited for every read
            if name not in self._piece_of:
                raise ValueError(f"tensor {name} includes unread bytes")
            # Keep the next file's held-back reads issued (see "Reads in
            # flight" in the module docstring).
            self.ring.poll()
            if start == end:
                return
            # Reads are in file order, and adjacent pieces can read the
            # same page; start at the first read that ends after the
            # tensor's first byte.
            index = bisect_right(self._read_index, start, key=_read_end)
            covered = start
            while covered < end and index < len(self._read_index):
                lo, hi, user_data = self._read_index[index]
                if lo > covered:
                    break
                res = self._results.get(user_data)
                if res is None:
                    res = self.ring.wait(user_data)
                    self._results[user_data] = res
                failure = self._read_failure(lo, hi - lo, res)
                if failure is not None:
                    raise RuntimeError(
                        f"dmabuf copier: read failed on {self.metadata.src}: {failure}"
                    )
                covered = min(end, hi)
                index += 1
            if covered != end:
                raise ValueError(f"tensor {name} includes unread bytes")


def _new_ring(queue_depth: int, stream_depth: Optional[int] = None) -> IoUring:
    entries = 1
    while entries < queue_depth:
        entries <<= 1
    return IoUring(
        entries=entries,
        buffer_slots=128,
        max_inflight=queue_depth,
        stream_depth=stream_depth,
    )


def _unavailable(reason: str) -> bool:
    """Report why the copier cannot run; the loader then uses another."""
    if strict_mode():
        raise RuntimeError(f"dmabuf copier: {reason}")
    warnings.warn(
        f"dmabuf copier unavailable ({reason})",
        UserWarning,
    )
    return False


def load_library_dmabuf(device: Device, **kwargs) -> Optional[bool]:
    if platform.system() != "Linux":
        return _unavailable("io_uring needs Linux")
    load_library_func(kwargs.get("framework"))
    return True


def init_and_check_dmabuf(device: Device, **kwargs) -> bool:
    """Check the GPU and io_uring before the loader allocates anything.

    Per-file refusals (the export, the registration, O_DIRECT) are not known
    here; the copier falls back to nogds for that file instead.
    """
    if device.type != DeviceType.CPU and not is_gpu_found():
        return _unavailable("GPU runtime library not found")
    if device.type in (DeviceType.CUDA, DeviceType.GPU) and not fstcpp.is_hip_found():
        # Ask the driver now, so a GPU that cannot export DMA-BUFs falls back
        # with that reason instead of an export failure on the first file.
        try:
            supported = cuda_dmabuf_supported(device.index)
        except (OSError, RuntimeError) as exc:
            return _unavailable(f"CUDA driver unavailable: {exc}")
        if not supported:
            return _unavailable(
                "the NVIDIA driver reports no DMA-BUF export for this GPU "
                "(CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED is 0; GeForce GPUs "
                "and GPUs older than Turing cannot export)"
            )
    try:
        if device.type in (DeviceType.CUDA, DeviceType.GPU):
            refused = probe_dmabuf_registration()
            if refused is not None:
                return _unavailable(refused)
        else:
            # Host memory uses ordinary fixed buffers; any io_uring will do.
            _new_ring(1).close()
    except OSError as exc:
        return _unavailable(f"io_uring setup failed: {exc}")
    return True


@register_copier_constructor(
    "dmabuf",
    DmabufFileCopier,
    load_library=load_library_dmabuf,
    init_and_check=init_and_check_dmabuf,
)
def new_dmabuf_file_copier(
    device: Device,
    framework: FrameworkOpBase,
    **kwargs,
) -> CopierConstructFunc:
    """Build DMA-BUF copiers sharing one io_uring instance per loader.

    ``select_copier`` has already run ``init_and_check_dmabuf``, which falls
    back to ``nogds`` when the platform, the GPU or io_uring cannot be used.
    Per-file refusals (export, registration, O_DIRECT) fall back inside the
    copier, so a loader keeps working on a mixed set of files.
    """
    io_bytes = _env_int("FASTSAFETENSORS_DMABUF_IO_BYTES", _DEFAULT_IO_BYTES)
    queue_depth = _env_int("FASTSAFETENSORS_DMABUF_QUEUE_DEPTH", _DEFAULT_QUEUE_DEPTH)
    # None keeps the default cap.
    register_bytes: Optional[int] = None
    if os.environ.get("FASTSAFETENSORS_DMABUF_REGISTER_BYTES", "").strip():
        register_bytes = _env_int("FASTSAFETENSORS_DMABUF_REGISTER_BYTES", 0)
    # None keeps the default of 1: no move.
    align: Optional[int] = None
    if os.environ.get("FASTSAFETENSORS_DMABUF_ALIGN", "").strip():
        align = _env_int("FASTSAFETENSORS_DMABUF_ALIGN", 0)
        _check_align(align)
    device_bytes = _env_int(
        "FASTSAFETENSORS_DMABUF_DEVICE_BYTES", _DEFAULT_DEVICE_BYTES
    )
    ring = _new_ring(
        queue_depth, max(1, device_bytes // _round_down(max(io_bytes, ALIGN)))
    )
    pool = DedicatedPool()

    fallback_cache: List[CopierConstructFunc] = []

    def construct_copier(
        metadata: SafeTensorsMetadata, device: Device, framework: FrameworkOpBase
    ) -> CopierInterface:
        return DmabufFileCopier(
            metadata,
            device,
            ring,
            framework,
            io_bytes=io_bytes,
            queue_depth=queue_depth,
            register_bytes=register_bytes,
            fallback_cache=fallback_cache,
            nogds_options=kwargs,
            align=align,
            pool=pool,
        )

    # Keep the ring alive as long as the constructor is referenced by the loader.
    construct_copier.ring = ring  # type: ignore[attr-defined]
    construct_copier.pool = pool  # type: ignore[attr-defined]
    # The loader drops the constructor when it closes; free the idle memory
    # then. Not at interpreter exit, when the GPU runtime may be gone.
    finalizer = weakref.finalize(construct_copier, pool.close)
    finalizer.atexit = False  # type: ignore[misc]  # a documented attribute
    return construct_copier
