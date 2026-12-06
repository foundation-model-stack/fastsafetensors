# SPDX-License-Identifier: Apache-2.0

"""Exercise the io_uring layer the dmabuf copier is built on."""

import ctypes
import errno
import fcntl
import mmap
import os
import struct

import pytest

from fastsafetensors.io_uring_dmabuf import IoUring


def test_ring_index_helpers_round_trip():
    """The ordered ring accesses read and write the addressed 32-bit word."""
    from fastsafetensors import cpp

    words = (ctypes.c_uint32 * 2)(0xDEADBEEF, 0)
    base = ctypes.addressof(words)
    assert cpp.ring_load_acquire(base) == 0xDEADBEEF
    cpp.ring_store_release(base + 4, 0xFFFFFFFF)
    assert words[1] == 0xFFFFFFFF and words[0] == 0xDEADBEEF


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

        self.hipGetDevice = self.cudaGetDevice = _Fn(get)
        self.hipSetDevice = self.cudaSetDevice = _Fn(set_)


class _Fn:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args):
        return self.fn(*args)


def test_device_scope_selects_and_restores_hip(monkeypatch):
    import fastsafetensors.io_uring_dmabuf as iod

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
    import fastsafetensors.io_uring_dmabuf as iod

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
    import fastsafetensors.io_uring_dmabuf as iod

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
    import fastsafetensors.io_uring_dmabuf as iod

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
    import fastsafetensors.io_uring_dmabuf as iod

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
    import fastsafetensors.io_uring_dmabuf as iod

    fake = fake_driver(current=0, dma_buf_supported=value)
    assert iod.cuda_dmabuf_supported(1) is bool(value)
    assert iod.cuda_dmabuf_supported(None) is bool(value)
    # A device attribute needs no context; none is made current.
    assert fake.sets == []


_UDMABUF_CREATE = (1 << 30) | (24 << 16) | (ord("u") << 8) | 0x42
_UDMABUF_FLAGS_CLOEXEC = 0x01
# Linux UAPI values, for Python builds whose os/fcntl modules lack them.
_MFD_ALLOW_SEALING = getattr(os, "MFD_ALLOW_SEALING", 0x0002)
_F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
_F_SEAL_SHRINK = getattr(fcntl, "F_SEAL_SHRINK", 0x0002)


def _memfd(name):
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, _MFD_ALLOW_SEALING)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.memfd_create(name.encode(), ctypes.c_uint(_MFD_ALLOW_SEALING))
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return fd


def _udmabuf(size):
    """A DMA-BUF over a sealed memfd, and a mapping of that memfd."""
    memfd = _memfd("fst-udmabuf")
    os.ftruncate(memfd, size)
    fcntl.fcntl(memfd, _F_ADD_SEALS, _F_SEAL_SHRINK)
    dev = os.open("/dev/udmabuf", os.O_RDWR | os.O_CLOEXEC)
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        arg = ctypes.create_string_buffer(
            struct.pack("IIQQ", memfd, _UDMABUF_FLAGS_CLOEXEC, 0, size)
        )
        fd = libc.ioctl(dev, ctypes.c_ulong(_UDMABUF_CREATE), arg)
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
    finally:
        os.close(dev)
    view = mmap.mmap(memfd, size)
    os.close(memfd)
    return fd, view


def test_read_fixed_into_registered_dmabuf(tmp_dir):
    """Register a real DMA-BUF and read a file into it with READ_FIXED.

    Runs where the kernel has io_uring DMA-BUF registered buffers for the
    test directory's file system and /dev/udmabuf is accessible; skips
    elsewhere. The other tests register host memory instead.
    """
    if not os.access("/dev/udmabuf", os.R_OK | os.W_OK):
        pytest.skip("/dev/udmabuf is not accessible")
    size = 1 << 20
    path = os.path.join(tmp_dir, "udmabuf-source.bin")
    payload = os.urandom(size)
    with open(path, "wb") as f:
        f.write(payload)
    try:
        target = os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError:
        pytest.skip("test directory rejects O_DIRECT")
    try:
        ring = IoUring(entries=4, buffer_slots=2)
    except OSError as exc:
        os.close(target)
        pytest.skip(f"io_uring unavailable: {exc}")
    dmabuf, view = _udmabuf(size)
    try:
        try:
            slot = ring.register_dmabuf(dmabuf, target)
        except OSError as exc:
            pytest.skip(f"kernel refused DMA-BUF registration: {exc}")
        user_data = ring.read_fixed(target, 0, slot, 0, size)
        ring.submit()
        res = ring.wait(user_data)
        ring.unregister(slot)
        if res in (-errno.EOPNOTSUPP, -errno.EINVAL):
            pytest.skip(f"file system has no DMA-BUF direct I/O: {res}")
        assert res == size
        assert view[:] == payload
    finally:
        ring.close()
        view.close()
        os.close(dmabuf)
        os.close(target)


def test_ring_submits_on_one_thread_while_others_wait(tmp_dir):
    """One thread queues reads while two others wait for them, as a loader
    does when it reads the next file while the current one is consumed."""
    import queue
    import threading

    block, count = 4096, 256
    path = os.path.join(tmp_dir, "ring-threads.bin")
    payload = os.urandom(block * count)
    with open(path, "wb") as f:
        f.write(payload)
    target = os.open(path, os.O_RDONLY)
    buf = mmap.mmap(-1, block * count)
    base = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    ring = IoUring(entries=16, buffer_slots=2, max_inflight=8)
    tokens: "queue.Queue" = queue.Queue()
    results = {}
    errors = []
    try:
        slot = ring.register_host(base, block * count)

        def submitter():
            try:
                for i in range(count):
                    user_data = ring.read_fixed(
                        target, i * block, slot, base + i * block, block
                    )
                    ring.submit()
                    tokens.put(user_data)
            except BaseException as exc:  # noqa: B902
                errors.append(exc)
            finally:
                tokens.put(None)
                tokens.put(None)

        def waiter():
            try:
                while (user_data := tokens.get()) is not None:
                    results[user_data] = ring.wait(user_data)
            except BaseException as exc:  # noqa: B902
                errors.append(exc)

        threads = [threading.Thread(target=f) for f in (submitter, waiter, waiter)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert not any(t.is_alive() for t in threads), "a thread did not finish"
        assert not errors, errors
        assert len(results) == count and set(results.values()) == {block}
        assert ring.inflight == 0 and ring.pending == 0
        ring.unregister(slot)
        assert bytes(buf) == payload
    finally:
        ring.close()
        os.close(target)


def _host_ring(entries=4, size=4096):
    buf = mmap.mmap(-1, size)
    base = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    ring = IoUring(entries=entries, buffer_slots=2)
    return ring, buf, base, ring.register_host(base, size)


def test_failed_submit_after_a_wait_still_wakes_the_other_waiters():
    """The thread that waits in the kernel wakes the others even when its
    submission after the wait fails; one of them then waits in its place.
    Reads from pipes complete only when the test writes to them."""
    import threading
    import time

    ring, buf, base, slot = _host_ring()
    pipes = [os.pipe(), os.pipe()]
    first = ring.read_fixed(pipes[0][0], 0, slot, base, 16)
    second = ring.read_fixed(pipes[1][0], 0, slot, base + 1024, 16)
    ring.submit()
    results = {}
    submit = ring._submit_locked
    failing = []

    def failing_submit():
        if threading.current_thread() in failing:
            failing.clear()
            raise OSError(errno.EIO, "injected")
        return submit()

    def wait(user_data):
        try:
            results[user_data] = ring.wait(user_data)
        except OSError as exc:
            results[user_data] = exc

    threads = [threading.Thread(target=wait, args=(u,)) for u in (first, second)]
    try:
        threads[0].start()
        while not ring._waiting:
            time.sleep(0.01)
        ring._submit_locked = failing_submit
        failing.append(threads[0])
        threads[1].start()
        time.sleep(0.1)  # the second thread now sleeps until it is woken
        os.write(pipes[0][1], b"x" * 16)
        threads[0].join(10)
        assert isinstance(results.get(first), OSError)
        os.write(pipes[1][1], b"y" * 16)
        threads[1].join(10)
        assert not threads[1].is_alive(), "the second waiter was never woken"
        assert results[second] == 16
    finally:
        with ring._cond:
            ring._cond.notify_all()
        for r, w in pipes:
            os.write(w, b"z" * 16)
        for t in threads:
            t.join(10)
        ring.close()
        for fds in pipes:
            for fd in fds:
                os.close(fd)


def test_submit_retries_an_interrupted_enter(monkeypatch, tmp_dir):
    """io_uring_enter interrupted by a signal is retried, not reported."""
    import fastsafetensors.io_uring_dmabuf as iud

    path = os.path.join(tmp_dir, "eintr.bin")
    with open(path, "wb") as f:
        f.write(os.urandom(4096))
    target = os.open(path, os.O_RDONLY)
    ring, buf, base, slot = _host_ring()
    real = iud._syscall
    interrupted = []

    def interrupt_once(*args):
        if args[0] == iud._SYS_IO_URING_ENTER and not interrupted:
            interrupted.append(True)
            ctypes.set_errno(errno.EINTR)
            return -1
        return real(*args)

    try:
        monkeypatch.setattr(iud, "_syscall", interrupt_once)
        user_data = ring.read_fixed(target, 0, slot, base, 4096)
        assert ring.submit() == 1 and interrupted
        assert ring.wait(user_data) == 4096
    finally:
        ring.close()
        os.close(target)


def test_unregister_refuses_a_free_slot():
    """A slot freed twice would be handed out to two registrations."""
    ring, buf, base, slot = _host_ring()
    try:
        ring.unregister(slot)
        with pytest.raises(ValueError):
            ring.unregister(slot)
        with pytest.raises(ValueError):
            ring.unregister(ring.buffer_slots)
    finally:
        ring.close()


def test_probe_tells_a_kernel_without_dmabuf_registration(monkeypatch):
    """EBADF for the invalid fd means the kernel has the series; EINVAL
    means it rejected the extended update and has not."""
    import fastsafetensors.io_uring_dmabuf as iud

    try:
        iud.IoUring(entries=1, buffer_slots=1).close()
    except OSError as exc:
        pytest.skip(f"io_uring unavailable: {exc}")
    for err, want in (
        (errno.EBADF, None),
        (errno.EINVAL, "the kernel has no io_uring DMA-BUF registered buffers"),
    ):

        def refuse(self, dmabuf_fd, target_fd, err=err):
            raise OSError(err, os.strerror(err))

        monkeypatch.setattr(iud.IoUring, "register_dmabuf", refuse)
        assert iud.probe_dmabuf_registration() == want
    monkeypatch.undo()
    # The real kernel answers one way or the other, never with a crash.
    assert iud.probe_dmabuf_registration() in (
        None,
        "the kernel has no io_uring DMA-BUF registered buffers",
    )


def test_modules_import_without_linux_only_calls():
    """The frameworks import this module on every platform. Importing it,
    the frameworks and the copier must not call os.sysconf or open the C
    library, which Windows does not provide."""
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
import fastsafetensors.frameworks._torch
import fastsafetensors.copier.dmabuf
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_ring_streams_issue_in_order_within_their_depth(tmp_dir):
    """Reads of one stream are issued in order, at most stream_depth at a
    time; queueing more never blocks, and waiting for the last read of a
    stream issues and completes the earlier ones."""
    block, count = 4096, 12
    path = os.path.join(tmp_dir, "ring-streams.bin")
    payload = os.urandom(block * count)
    with open(path, "wb") as f:
        f.write(payload)
    target = os.open(path, os.O_RDONLY)
    buf = mmap.mmap(-1, block * count)
    base = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    ring = IoUring(entries=16, buffer_slots=2, stream_depth=2)
    try:
        slot = ring.register_host(base, block * count)
        tokens = {"a": [], "b": []}
        for i in range(count):
            stream = "a" if i < count // 2 else "b"
            tokens[stream].append(
                ring.read_fixed(
                    target, i * block, slot, base + i * block, block, stream=stream
                )
            )
        # Two of each stream issued, the rest held back in order.
        assert ring.inflight + ring.pending == 4
        held = {k: [entry[0] for entry in q] for k, q in ring._streams.items()}
        assert held == {"a": tokens["a"][2:], "b": tokens["b"][2:]}
        for stream in ("b", "a"):
            assert ring.wait(tokens[stream][-1]) == block
        for user_data in tokens["a"][:-1] + tokens["b"][:-1]:
            assert ring.wait(user_data) == block
        assert ring.inflight == 0 and ring.pending == 0 and not ring._streams
        ring.unregister(slot)
        assert bytes(buf) == payload
    finally:
        ring.close()
        os.close(target)


def test_held_back_reads_are_issued_by_any_call_into_the_ring():
    """A stream's held-back reads are issued as its earlier reads are
    collected, also when the caller asks for a read already collected.
    Each read is from its own pipe, so it completes when the test writes."""
    import time

    ring, buf, base, slot = _host_ring(entries=8)
    ring.stream_depth = 1
    pipes = [os.pipe() for _ in range(4)]
    try:
        a1, b1, b2, b3 = [
            ring.read_fixed(r, 0, slot, base + i * 16, 16, stream=s)
            for i, ((r, w), s) in enumerate(zip(pipes, "abbb"))
        ]
        ring.submit()
        for i in (0, 1):
            os.write(pipes[i][1], b"x" * 16)
        time.sleep(0.05)  # a1 and b1 complete in the kernel
        assert ring.wait(a1) == 16  # collects a1 and b1, issues b2
        os.write(pipes[2][1], b"x" * 16)
        time.sleep(0.05)  # b2 completes in the kernel
        assert ring.wait(b1) == 16  # already collected: still issues b3
        assert not ring._streams, "b3 is still held back"
        os.write(pipes[3][1], b"x" * 16)
        assert ring.wait(b2) == 16 and ring.wait(b3) == 16
        ring.poll()
        assert ring.inflight == 0 and ring.pending == 0
        ring.unregister(slot)
    finally:
        ring.close()
        for fds in pipes:
            for fd in fds:
                os.close(fd)


@pytest.fixture
def fake_dedicated(monkeypatch):
    """Dedicated allocations without a GPU: record mallocs, syncs and frees."""
    import fastsafetensors.io_uring_dmabuf as mod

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
