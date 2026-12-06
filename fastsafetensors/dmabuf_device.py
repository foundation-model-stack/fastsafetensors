# SPDX-License-Identifier: Apache-2.0
"""Device memory for the dmabuf copier.

This module exports device memory as DMA-BUFs and registers device ranges
with an io_uring ring from ``io_uring_dmabuf``. It also makes the dedicated
allocations that the copier reads into, keeps them in a pool for reuse, and
selects devices and copies between them: through the HIP runtime on ROCm
and through the CUDA driver API on NVIDIA. The frameworks free dedicated
allocations through ``release_dedicated``, so they import this module on
every platform; it opens no runtime library at import.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import os
import threading
from typing import Dict, Iterator, List, Optional, Tuple

from .io_uring_dmabuf import DMABUF_REGISTER_MAX_BYTES, IoUring, page_size

# ---------------------------------------------------------------------------
# DMA-BUF export of device memory
# ---------------------------------------------------------------------------


def export_device_range(ptr: int, size: int, is_hip: bool) -> Tuple[int, int, int]:
    """Export ``[ptr, ptr+size)`` of GPU memory as a DMA-BUF.

    Returns ``(fd, offset, dmabuf_size)``. ``offset`` is where ``ptr`` sits
    inside the exported buffer: NVIDIA exports exactly the requested range
    (offset 0); ROCm may export the whole backing allocation and reports where
    the slice starts. ``dmabuf_size`` is the exported buffer's full size, which
    is what the kernel's registration cap applies to.
    """
    if ptr % page_size() or size % page_size():
        raise ValueError(
            f"DMA-BUF export needs a page-aligned range, got {ptr:#x}+{size}"
        )
    if is_hip:
        lib = _shared_lib("libhsa-runtime64.so.1")
        fn = lib.hsa_amd_portable_export_dmabuf
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        fn.restype = ctypes.c_int
        fd = ctypes.c_int(-1)
        off = ctypes.c_uint64(0)
        rc = fn(ptr, size, ctypes.byref(fd), ctypes.byref(off))
        if rc != 0:
            raise RuntimeError(f"hsa_amd_portable_export_dmabuf failed: status {rc}")
        offset = int(off.value)
    else:
        lib = _cuda_driver()
        fn = lib.cuMemGetHandleForAddressRange
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        fn.restype = ctypes.c_int
        fd = ctypes.c_int(-1)
        CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD = 1
        rc = fn(ctypes.byref(fd), ptr, size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0)
        if rc != 0:
            raise RuntimeError(
                f"cuMemGetHandleForAddressRange failed: CUresult {rc} "
                "(needs the NVIDIA open kernel modules)"
            )
        offset = 0
    dmabuf_size = os.fstat(fd.value).st_size
    if offset + size > dmabuf_size:
        os.close(fd.value)
        raise RuntimeError(
            f"exported DMA-BUF of {dmabuf_size} bytes does not cover "
            f"offset {offset} + {size}"
        )
    return fd.value, offset, dmabuf_size


class RegisteredRegion:
    """One registered slot and the byte range of the destination it covers."""

    __slots__ = ("slot", "dev_start", "dev_end", "buf_off", "fd")

    def __init__(self, slot: int, dev_start: int, dev_end: int, buf_off: int, fd: int):
        self.slot = slot
        self.dev_start = dev_start  # absolute destination address
        self.dev_end = dev_end
        self.buf_off = buf_off  # READ_FIXED addr for dev_start
        self.fd = fd  # dma-buf fd, or -1 for host memory


def register_destination(
    ring: IoUring,
    base: int,
    length: int,
    target_fd: int,
    is_device: bool,
    is_hip: bool,
    max_bytes: int = DMABUF_REGISTER_MAX_BYTES,
) -> List[RegisteredRegion]:
    """Register ``[base, base+length)`` for reads from ``target_fd``.

    Device memory is exported and registered in slices of at most
    ``max_bytes`` so each DMA-BUF stays under the kernel's per-registration
    cap. Host memory is registered as one ordinary fixed buffer. On failure,
    every slice registered so far is released.
    """
    if base % page_size() or length % page_size():
        raise ValueError(f"destination {base:#x}+{length} is not page aligned")
    regions: List[RegisteredRegion] = []
    try:
        if not is_device:
            slot = ring.register_host(base, length)
            regions.append(RegisteredRegion(slot, base, base + length, base, -1))
            return regions
        off = 0
        while off < length:
            chunk = min(max_bytes, length - off)
            fd, export_off, dmabuf_size = export_device_range(base + off, chunk, is_hip)
            try:
                slot = ring.register_dmabuf(fd, target_fd)
            except BaseException:
                os.close(fd)
                raise
            regions.append(
                RegisteredRegion(slot, base + off, base + off + chunk, export_off, fd)
            )
            off += chunk
    except BaseException:
        release_regions(ring, regions)
        raise
    return regions


def release_regions(
    ring: IoUring, regions: List[RegisteredRegion]
) -> Optional[Exception]:
    """Unregister and close every region; return the first error, if any."""
    first: Optional[Exception] = None
    for region in regions:
        try:
            ring.unregister(region.slot)
        except Exception as exc:
            if first is None:
                first = exc
        if region.fd >= 0:
            try:
                os.close(region.fd)
            except OSError as exc:
                if first is None:
                    first = exc
            region.fd = -1
    regions.clear()
    return first


# ---------------------------------------------------------------------------
# Device runtime: HIP runtime on ROCm, CUDA driver API on NVIDIA
# ---------------------------------------------------------------------------
#
# On ROCm the copier calls the HIP runtime, libamdhip64.so, which resolves to
# the library the framework already loaded.
#
# On NVIDIA it calls the CUDA driver API in libcuda.so.1, not the runtime.
# Every NVIDIA driver installs libcuda.so.1 under that name, and there is
# one driver per process. The runtime is different: pip wheels ship only
# versioned names (libcudart.so.12, libcudart.so.13), so opening a bare
# libcudart.so fails in a pip-only environment, and where a CUDA toolkit is
# installed it can open a second runtime, of another version, next to the
# framework's. The driver API works in the device's primary context, which
# is the context the CUDA runtime, and therefore PyTorch, uses.


@functools.lru_cache(maxsize=None)
def _shared_lib(name: str) -> ctypes.CDLL:
    """Open a runtime library once per process.

    Each ``ctypes.CDLL`` object builds its own function-pointer class and
    sits in a reference cycle, so opening the library on every call leaves
    garbage that only the cycle collector frees: four objects of this kind
    per loaded file.
    """
    return ctypes.CDLL(name)


def _runtime(is_hip: bool):
    """The HIP runtime. NVIDIA goes through ``_cuda_driver`` instead."""
    assert is_hip, "the CUDA path uses the driver API"
    return _shared_lib("libamdhip64.so")


_CUDA_DRIVER_LIB = "libcuda.so.1"
# CUdevice_attribute value from cuda.h.
CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED = 124

_CUDA_SIGNATURES = {
    "cuInit": [ctypes.c_uint],
    "cuDeviceGet": [ctypes.POINTER(ctypes.c_int), ctypes.c_int],
    "cuDeviceGetAttribute": [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int],
    "cuDevicePrimaryCtxRetain": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int],
    "cuCtxGetCurrent": [ctypes.POINTER(ctypes.c_void_p)],
    "cuCtxSetCurrent": [ctypes.c_void_p],
    "cuCtxGetDevice": [ctypes.POINTER(ctypes.c_int)],
    "cuCtxSynchronize": [],
    "cuMemAlloc_v2": [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t],
    "cuMemFree_v2": [ctypes.c_uint64],
    "cuMemcpyDtoD_v2": [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t],
}


def _cuda_check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed: CUresult {rc}")


@functools.lru_cache(maxsize=None)
def _cuda_driver() -> ctypes.CDLL:
    """Open and initialize the CUDA driver library once per process."""
    lib = ctypes.CDLL(_CUDA_DRIVER_LIB)
    for name, argtypes in _CUDA_SIGNATURES.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int
    _cuda_check(lib.cuInit(0), "cuInit")
    return lib


@functools.lru_cache(maxsize=None)
def _cuda_primary_context(index: int) -> int:
    """Retain device ``index``'s primary context for the life of the process.

    The CUDA runtime retains a primary context the same way once it
    initializes a device, and never releases it before exit. Releasing it
    here could destroy the context, and every allocation in it, when the
    framework has not touched the device yet.
    """
    lib = _cuda_driver()
    dev = ctypes.c_int(0)
    _cuda_check(lib.cuDeviceGet(ctypes.byref(dev), index), f"cuDeviceGet({index})")
    ctx = ctypes.c_void_p(0)
    _cuda_check(
        lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev),
        f"cuDevicePrimaryCtxRetain({index})",
    )
    if not ctx.value:
        raise RuntimeError(f"cuDevicePrimaryCtxRetain({index}) returned no context")
    return int(ctx.value)


@contextlib.contextmanager
def _cuda_context(index: Optional[int]) -> Iterator[int]:
    """Make device ``index``'s primary context current; yield the device.

    With ``index`` None, keep the thread's current context, or use device
    0's primary context when the thread has none, which is the device the
    CUDA runtime picks for a thread that never selected one. The previous
    context is restored on exit.
    """
    lib = _cuda_driver()
    prev = ctypes.c_void_p(0)
    _cuda_check(lib.cuCtxGetCurrent(ctypes.byref(prev)), "cuCtxGetCurrent")
    if index is None:
        if prev.value:
            dev = ctypes.c_int(0)
            _cuda_check(lib.cuCtxGetDevice(ctypes.byref(dev)), "cuCtxGetDevice")
            yield dev.value
            return
        index = 0
    target = _cuda_primary_context(index)
    if prev.value == target:
        yield index
        return
    _cuda_check(lib.cuCtxSetCurrent(target), f"cuCtxSetCurrent({index})")
    try:
        yield index
    finally:
        lib.cuCtxSetCurrent(prev)


def cuda_dmabuf_supported(index: Optional[int]) -> bool:
    """Whether the driver can export device ``index``'s memory as a DMA-BUF.

    GeForce drivers report 0 and refuse ``cuMemGetHandleForAddressRange``
    with ``CUDA_ERROR_NOT_SUPPORTED`` (801). GPUs older than Turing, which
    the open kernel modules do not support, report 0 too. Raises ``OSError`` when the
    driver library cannot be opened and ``RuntimeError`` when a driver call
    fails.
    """
    lib = _cuda_driver()
    if index is None:
        # The device of the thread's current context, else device 0. A
        # device attribute needs no context, so none is created here.
        index = 0
        ctx = ctypes.c_void_p(0)
        _cuda_check(lib.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        if ctx.value:
            current = ctypes.c_int(0)
            _cuda_check(lib.cuCtxGetDevice(ctypes.byref(current)), "cuCtxGetDevice")
            index = current.value
    dev = ctypes.c_int(0)
    _cuda_check(lib.cuDeviceGet(ctypes.byref(dev), index), "cuDeviceGet")
    value = ctypes.c_int(0)
    _cuda_check(
        lib.cuDeviceGetAttribute(
            ctypes.byref(value), CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, dev
        ),
        "cuDeviceGetAttribute(DMA_BUF_SUPPORTED)",
    )
    return value.value != 0


@contextlib.contextmanager
def device_scope(index: Optional[int], is_hip: bool) -> Iterator[None]:
    """Make ``index`` the calling thread's current device, then restore it.

    The current device is per thread and starts at 0 in a new thread, such
    as a pipelined loader's producer. Allocation, export and device copies
    for a load must run on the target device. With ``index`` None, ROCm
    keeps the thread's current device; on NVIDIA the thread's current
    context is kept, or device 0's primary context is made current for the
    scope when the thread has none.
    """
    if not is_hip:
        with _cuda_context(index):
            yield
        return
    if index is None:
        yield
        return
    lib = _runtime(is_hip)
    get = lib.hipGetDevice
    set_ = lib.hipSetDevice
    get.argtypes = [ctypes.POINTER(ctypes.c_int)]
    get.restype = ctypes.c_int
    set_.argtypes = [ctypes.c_int]
    set_.restype = ctypes.c_int
    prev = ctypes.c_int(0)
    rc = get(ctypes.byref(prev))
    if rc != 0:
        raise RuntimeError(f"hipGetDevice: {rc}")
    if prev.value == index:
        yield
        return
    rc = set_(index)
    if rc != 0:
        raise RuntimeError(f"hipSetDevice({index}): {rc}")
    try:
        yield
    finally:
        set_(prev.value)


# ---------------------------------------------------------------------------
# Dedicated device allocations (one driver allocation per buffer)
# ---------------------------------------------------------------------------
#
# A caching allocator may hand out a slice of a much larger driver allocation,
# and the ROCm exporter exports the whole allocation that contains a pointer.
# The kernel limits the size of each registered DMA-BUF, so an arena piece
# that must be registered needs its own driver allocation of at most the
# copier's registration size. These helpers allocate straight from the
# device runtime and record the pointer so the framework frees it the same
# way.

# ptr -> (size, is_hip, device index)
_DEDICATED: Dict[int, Tuple[int, bool, int]] = {}
# ptr -> the pool that takes the allocation back when it is freed
_POOLED: Dict[int, "DedicatedPool"] = {}
_HIP_MEMCPY_D2D = 3


def dedicated_malloc(size: int, is_hip: bool) -> int:
    """Allocate ``size`` bytes on the current device.

    Call it inside ``device_scope`` for the target device.
    """
    if not is_hip:
        lib = _cuda_driver()
        with _cuda_context(None) as dev_index:
            dptr = ctypes.c_uint64(0)
            rc = lib.cuMemAlloc_v2(ctypes.byref(dptr), size)
        if rc != 0 or not dptr.value:
            raise MemoryError(f"cuMemAlloc({size}) failed: CUresult {rc}")
        _DEDICATED[int(dptr.value)] = (size, False, dev_index)
        return int(dptr.value)
    lib = _runtime(is_hip)
    get = lib.hipGetDevice
    get.argtypes = [ctypes.POINTER(ctypes.c_int)]
    get.restype = ctypes.c_int
    dev = ctypes.c_int(0)
    rc = get(ctypes.byref(dev))
    if rc != 0:
        raise RuntimeError(f"hipGetDevice: {rc}")
    fn = lib.hipMalloc
    fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    fn.restype = ctypes.c_int
    ptr = ctypes.c_void_p(0)
    rc = fn(ctypes.byref(ptr), size)
    if rc != 0 or not ptr.value:
        raise MemoryError(f"hipMalloc({size}) failed: {rc}")
    _DEDICATED[int(ptr.value)] = (size, True, dev.value)
    return int(ptr.value)


def release_dedicated(ptr: int) -> bool:
    """Free a dedicated allocation; False when ``ptr`` is not one.

    An allocation from an open ``DedicatedPool`` goes back to that pool.
    """
    pool = _POOLED.pop(ptr, None)
    if pool is not None and pool._take_back(ptr):
        return True
    return _free_dedicated(ptr)


def _free_dedicated(ptr: int) -> bool:
    entry = _DEDICATED.pop(ptr, None)
    if entry is None:
        return False
    _size, is_hip, dev_index = entry
    if not is_hip:
        lib = _cuda_driver()
        # The caller may be any thread, so free in the allocation's own
        # context. cudaFree waits for the device first; keep that, so no
        # queued copy still uses the memory.
        with _cuda_context(dev_index):
            _cuda_check(lib.cuCtxSynchronize(), "cuCtxSynchronize")
            _cuda_check(lib.cuMemFree_v2(ptr), "cuMemFree")
        return True
    lib = _runtime(is_hip)
    fn = lib.hipFree
    fn.argtypes = [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    rc = fn(ptr)
    if rc != 0:
        raise RuntimeError(f"hipFree failed: {rc}")
    return True


def _synchronize_device_of(ptr: int) -> None:
    """Wait for the queued work of the device that holds ``ptr``."""
    _size, is_hip, dev_index = _DEDICATED[ptr]
    if not is_hip:
        lib = _cuda_driver()
        with _cuda_context(dev_index):
            _cuda_check(lib.cuCtxSynchronize(), "cuCtxSynchronize")
        return
    lib = _runtime(is_hip)
    fn = lib.hipDeviceSynchronize
    fn.argtypes = []
    fn.restype = ctypes.c_int
    with device_scope(dev_index, is_hip):
        rc = fn()
    if rc != 0:
        raise RuntimeError(f"hipDeviceSynchronize failed: {rc}")


class DedicatedPool:
    """Keep freed dedicated allocations of one device for reuse.

    A loader that reads one file after another frees a file's memory when
    its tensors are consumed and allocates the next file's memory soon
    after. On ROCm the driver's memory counter keeps counting freed
    memory for tens of milliseconds after the free, so for that time it
    reports the old and the new allocation together. An allocation made through a
    pool goes back to the pool when the framework frees it, once the
    device has finished its queued work, as freeing it would. ``malloc``
    takes the smallest idle allocation that holds the request and is at
    most twice its size; when none fits, it frees the idle allocations
    before it allocates. ``close`` frees the idle allocations, and memory
    freed after it goes back to the driver.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._idle: List[int] = []
        self._closed = False
        self.reused = 0  # allocations served from idle memory

    def malloc(self, size: int, is_hip: bool, limit: Optional[int] = None) -> int:
        """Allocate ``size`` bytes, reusing idle memory of at most ``limit``.

        Call it inside ``device_scope`` for the pool's device.
        """
        largest = 2 * size if limit is None else min(2 * size, limit)
        with self._lock:
            fits = [p for p in self._idle if size <= _DEDICATED[p][0] <= largest]
            if fits and not self._closed:
                ptr = min(fits, key=lambda p: _DEDICATED[p][0])
                self._idle.remove(ptr)
                _POOLED[ptr] = self
                self.reused += 1
                return ptr
            stale, self._idle = self._idle, []
        for ptr in stale:
            _free_dedicated(ptr)
        ptr = dedicated_malloc(size, is_hip)
        with self._lock:
            if not self._closed:
                _POOLED[ptr] = self
        return ptr

    def forget(self, ptr: int) -> None:
        """Free ``ptr`` to the driver, not back to this pool, when it is freed.

        For memory a read may still be writing into: the kernel holds the
        exported buffer until the read finishes, so the driver does not
        hand it out before then, but this pool would.
        """
        if _POOLED.get(ptr) is self:
            del _POOLED[ptr]

    def _take_back(self, ptr: int) -> bool:
        if self._closed:
            return False
        # Freeing waits for the device; so does handing the memory back,
        # so that no queued copy still reads it when the next file's
        # reads overwrite it.
        _synchronize_device_of(ptr)
        with self._lock:
            if self._closed:
                return False
            self._idle.append(ptr)
            return True

    def close(self) -> None:
        """Free the idle allocations; later frees go back to the driver."""
        with self._lock:
            self._closed = True
            idle, self._idle = self._idle, []
        for ptr in idle:
            _free_dedicated(ptr)


def device_memcpy(dst: int, src: int, size: int, is_hip: bool) -> None:
    """Device-to-device copy, ordered on the legacy default stream.

    As with ``cudaMemcpy``, the copy is ordered with later work on the same
    device but the host does not wait for it.
    """
    if not is_hip:
        lib = _cuda_driver()
        with _cuda_context(None):
            _cuda_check(lib.cuMemcpyDtoD_v2(dst, src, size), "cuMemcpyDtoD")
        return
    lib = _runtime(is_hip)
    fn = lib.hipMemcpy
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    fn.restype = ctypes.c_int
    rc = fn(dst, src, size, _HIP_MEMCPY_D2D)
    if rc != 0:
        raise RuntimeError(f"hipMemcpy failed: {rc}")
