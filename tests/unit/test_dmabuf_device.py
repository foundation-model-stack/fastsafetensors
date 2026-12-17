# SPDX-License-Identifier: Apache-2.0
"""Device memory helpers of the dmabuf copier, driven by fake runtimes."""

import ctypes

import pytest


class _FakeRuntime:
    """Records the runtime's current-device calls for one thread."""

    def __init__(self, current):
        self.current = current
        self.calls = []

        def get(ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = self.current
            return 0

        def set_(index):
            self.calls.append(index)
            self.current = index
            return 0

        self.hipGetDevice = _Fn(get)
        self.hipSetDevice = _Fn(set_)


class _Fn:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args):
        return self.fn(*args)


def test_device_scope_selects_and_restores_hip(monkeypatch):
    import fastsafetensors.dmabuf_device as iod

    fake = _FakeRuntime(current=0)
    monkeypatch.setattr(iod, "_runtime", lambda hip: fake)
    with iod.device_scope(3, True):
        assert fake.current == 3
    assert fake.current == 0 and fake.calls == [3, 0]
    fake.calls.clear()
    with iod.device_scope(0, True):
        pass
    with iod.device_scope(None, True):
        pass
    assert fake.calls == []


class _FakeDriver:
    """Models the CUDA driver calls the copier makes, for one thread.

    Context handles are 0x1000 + device index; 0 means no current context.
    """

    def __init__(self, current=0, dma_buf_supported=1):
        self.current = current
        self.sets = []
        self.allocs = {}
        self.events = []
        self.next_ptr = 0x7000_0000
        self.dma_buf_supported = dma_buf_supported

        def out(ptr, ctype, value):
            ctypes.cast(ptr, ctypes.POINTER(ctype))[0] = value

        def get_current(p):
            out(p, ctypes.c_void_p, self.current or None)
            return 0

        def set_current(ctx):
            ctx = ctx.value if isinstance(ctx, ctypes.c_void_p) else ctx
            self.sets.append(ctx or 0)
            self.current = ctx or 0
            return 0

        def get_device(p):
            if not self.current:
                return 201  # CUDA_ERROR_INVALID_CONTEXT
            out(p, ctypes.c_int, self.current - 0x1000)
            return 0

        def device_get(p, index):
            out(p, ctypes.c_int, index)
            return 0

        def attribute(p, attr, dev):
            out(p, ctypes.c_int, self.dma_buf_supported if attr == 124 else 0)
            return 0

        def alloc(p, size):
            if not self.current:
                return 201
            ptr = self.next_ptr
            self.next_ptr += 1 << 20
            self.allocs[ptr] = self.current
            out(p, ctypes.c_uint64, ptr)
            return 0

        def sync():
            self.events.append(("sync", self.current))
            return 0

        def free(ptr):
            if self.allocs.pop(ptr, None) != self.current:
                return 201  # freed outside its own context
            self.events.append(("free", self.current))
            return 0

        def copy(dst, src, size):
            if not self.current:
                return 201
            self.events.append(("copy", self.current))
            return 0

        self.cuCtxGetCurrent = _Fn(get_current)
        self.cuCtxSetCurrent = _Fn(set_current)
        self.cuCtxGetDevice = _Fn(get_device)
        self.cuDeviceGet = _Fn(device_get)
        self.cuDeviceGetAttribute = _Fn(attribute)
        self.cuMemAlloc_v2 = _Fn(alloc)
        self.cuCtxSynchronize = _Fn(sync)
        self.cuMemFree_v2 = _Fn(free)
        self.cuMemcpyDtoD_v2 = _Fn(copy)


@pytest.fixture
def fake_driver(monkeypatch):
    import fastsafetensors.dmabuf_device as iod

    def install(**kwargs):
        fake = _FakeDriver(**kwargs)
        monkeypatch.setattr(iod, "_cuda_driver", lambda: fake)
        monkeypatch.setattr(iod, "_cuda_primary_context", lambda i: 0x1000 + i)
        monkeypatch.setattr(
            iod, "_runtime", lambda hip: pytest.fail("CUDA must not load a runtime")
        )
        return fake

    return install


def test_device_scope_selects_and_restores_cuda(fake_driver):
    import fastsafetensors.dmabuf_device as iod

    fake = fake_driver(current=0x1000)
    with iod.device_scope(3, False):
        assert fake.current == 0x1003
    assert fake.current == 0x1000 and fake.sets == [0x1003, 0x1000]
    fake.sets.clear()
    with iod.device_scope(0, False):
        pass
    with iod.device_scope(None, False):
        pass
    assert fake.sets == []


def test_cuda_thread_without_context_uses_device_zero(fake_driver):
    """A new thread has no current context; the runtime would pick device 0."""
    import fastsafetensors.dmabuf_device as iod

    fake = fake_driver(current=0)
    with iod.device_scope(None, False):
        assert fake.current == 0x1000
    assert fake.current == 0
    ptr = iod.dedicated_malloc(4096, False)
    assert fake.allocs[ptr] == 0x1000 and fake.current == 0
    iod.device_memcpy(ptr, ptr, 4096, False)
    assert fake.events == [("copy", 0x1000)] and fake.current == 0
    assert iod.release_dedicated(ptr)


def test_cuda_free_runs_in_the_allocation_context(fake_driver):
    """The framework may free from another thread or device."""
    import fastsafetensors.dmabuf_device as iod

    fake = fake_driver(current=0x1000)
    with iod.device_scope(2, False):
        ptr = iod.dedicated_malloc(4096, False)
    assert fake.allocs[ptr] == 0x1002
    assert iod.release_dedicated(ptr)
    assert fake.events == [("sync", 0x1002), ("free", 0x1002)]
    assert fake.current == 0x1000
    assert not iod.release_dedicated(ptr)


@pytest.mark.parametrize("value", [0, 1])
def test_cuda_dmabuf_supported_reads_the_attribute(fake_driver, value):
    import fastsafetensors.dmabuf_device as iod

    fake = fake_driver(current=0, dma_buf_supported=value)
    assert iod.cuda_dmabuf_supported(1) is bool(value)
    assert iod.cuda_dmabuf_supported(None) is bool(value)
    # A device attribute needs no context; none is made current.
    assert fake.sets == []


def test_modules_import_without_linux_only_calls():
    """The frameworks import the device module on every platform.
    Importing it, the ring module, the frameworks and the copier must not
    call os.sysconf or open the C library, which Windows does not provide."""
    import subprocess
    import sys

    code = """
import ctypes, os
real_sysconf = os.sysconf
def sysconf(name):
    if name in ("SC_PAGE_SIZE", "SC_PAGESIZE"):
        raise AssertionError("os.sysconf does not exist on Windows")
    return real_sysconf(name)
os.sysconf = sysconf
real = ctypes.CDLL.__init__
def no_libc(self, name, *args, **kwargs):
    if name is None:
        raise TypeError("no C library")
    real(self, name, *args, **kwargs)
ctypes.CDLL.__init__ = no_libc
import fastsafetensors.io_uring_dmabuf
import fastsafetensors.dmabuf_device
import fastsafetensors.frameworks._torch
import fastsafetensors.copier.dmabuf
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


@pytest.fixture
def fake_dedicated(monkeypatch):
    """Dedicated allocations without a GPU: record mallocs, syncs and frees."""
    import fastsafetensors.dmabuf_device as mod

    log = {"malloc": [], "sync": [], "free": []}
    next_ptr = [1 << 32]

    def malloc(size, is_hip):
        ptr = next_ptr[0]
        next_ptr[0] += 1 << 33
        mod._DEDICATED[ptr] = (size, is_hip, 0)
        log["malloc"].append(size)
        return ptr

    def free(ptr):
        log["free"].append(mod._DEDICATED.pop(ptr)[0])
        return True

    monkeypatch.setattr(mod, "dedicated_malloc", malloc)
    monkeypatch.setattr(mod, "_free_dedicated", free)
    monkeypatch.setattr(mod, "_synchronize_device_of", log["sync"].append)
    yield mod, log
    mod._POOLED.clear()


def test_dedicated_pool_reuses_freed_memory(fake_dedicated):
    """A freed allocation serves the next one that fits, after the device
    finished its queued work; close frees what is idle and later frees go
    back to the driver."""
    mod, log = fake_dedicated
    pool = mod.DedicatedPool()
    big = pool.malloc(1000, True)
    small = pool.malloc(900, True)
    assert mod.release_dedicated(big) and mod.release_dedicated(small)
    assert log["sync"] == [big, small] and log["free"] == []
    # The smallest idle allocation that holds the request.
    assert pool.malloc(800, True) == small and pool.reused == 1
    # None is under the limit: the idle ones are freed before allocating.
    third = pool.malloc(800, True, limit=900)
    assert third not in (big, small) and log["free"] == [1000]
    assert mod.release_dedicated(third)
    pool.close()
    assert sorted(log["free"]) == [800, 1000]
    # Memory freed after close goes straight back to the driver.
    assert mod.release_dedicated(small) and sorted(log["free"]) == [800, 900, 1000]
    assert log["malloc"] == [1000, 900, 800] and not mod._POOLED


def test_dedicated_pool_skips_memory_twice_the_request(fake_dedicated):
    """A request much smaller than the idle memory allocates anew rather
    than hold the large allocation."""
    mod, log = fake_dedicated
    pool = mod.DedicatedPool()
    assert mod.release_dedicated(pool.malloc(4096, False))
    assert pool.malloc(1024, False) and pool.reused == 0
    assert log["free"] == [4096]
    pool.close()


def test_dedicated_pool_forgotten_memory_goes_to_the_driver(fake_dedicated):
    """Memory a read may still write into is never handed out again by the
    pool: once forgotten, freeing it frees it to the driver."""
    mod, log = fake_dedicated
    pool = mod.DedicatedPool()
    ptr = pool.malloc(1000, True)
    pool.forget(ptr)
    assert mod.release_dedicated(ptr)
    assert log["free"] == [1000] and pool.malloc(1000, True) != ptr
    assert pool.reused == 0
    pool.close()
