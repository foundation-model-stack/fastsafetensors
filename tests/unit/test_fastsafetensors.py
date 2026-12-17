# SPDX-License-Identifier: Apache-2.0

import gc
import itertools
import json
import os
import shutil
import sys
import tempfile
from collections import Counter, OrderedDict
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from fastsafetensors import (
    ParallelLoader,
    SafeTensorsFileLoader,
    SafeTensorsMetadata,
    SingleGroup,
    TensorFrame,
)
from fastsafetensors import cpp as fstcpp
from fastsafetensors import (
    fastsafe_open,
)
from fastsafetensors.common import get_device_numa_node, is_gpu_found
from fastsafetensors.copier.fgds import FgdsFileCopier, get_fgds_device_id
from fastsafetensors.copier.gds import GdsFileCopier
from fastsafetensors.copier.nogds import NoGdsFileCopier
from fastsafetensors.copier.unified import UnifiedMemCopier, is_unified_memory_system
from fastsafetensors.dlpack import from_cuda_buffer
from fastsafetensors.frameworks import FrameworkOpBase
from fastsafetensors.parallel_loader import PipelineParallel
from fastsafetensors.st_types import Device, DeviceType, DType


def load_safetensors_file(
    filename: str,
    device: Device,
    framework: FrameworkOpBase,
    to_dtype: DType = DType.AUTO,
) -> Dict[str, Any]:
    if framework.get_name() == "pytorch":
        from safetensors.torch import load_file
    elif framework.get_name() == "paddle":
        from safetensors.paddle import load_file
    else:
        raise Exception(f"unkown framework: {framework.get_name()}")
    d = load_file(filename, device.as_str())
    if to_dtype != DType.AUTO:
        if framework.get_name() == "pytorch":
            from fastsafetensors.frameworks._torch import dtype_convert
        elif framework.get_name() == "paddle":
            from fastsafetensors.frameworks._paddle import dtype_convert

        for k, t in d.items():
            d[k] = t.to(dtype=dtype_convert[to_dtype])
    return d


def save_safetensors_file(
    tensors: Dict[str, Any],
    filename: str,
    metadata: Dict[str, str],
    framework: FrameworkOpBase,
) -> None:
    if framework.get_name() == "pytorch":
        from safetensors.torch import save_file
    elif framework.get_name() == "paddle":
        from safetensors.paddle import save_file
    else:
        raise Exception(f"unkown framework: {framework.get_name()}")
    save_file(tensors, filename, metadata)


def get_and_check_device(framework: FrameworkOpBase):
    dev_is_gpu = is_gpu_found()
    device = "cpu"
    if dev_is_gpu:
        if framework.get_name() == "pytorch":
            device = "cuda:0"
        elif framework.get_name() == "paddle":
            device = "gpu:0"
    return Device.from_str(device), dev_is_gpu


def run_nogds_file_read(
    input_file: str, framework: FrameworkOpBase
) -> Tuple[SafeTensorsMetadata, fstcpp.gds_device_buffer]:
    flags = os.O_RDONLY
    if sys.platform == "win32" and hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(input_file, flags, 0o644)
    meta = SafeTensorsMetadata.from_file(input_file, framework)
    size = meta.size_bytes - meta.header_length
    device, dev_is_gpu = get_and_check_device(framework)
    gbuf = framework.alloc_tensor_memory(size, device)
    reader = fstcpp.nogds_file_reader(
        False, 20 * 1024, 1, dev_is_gpu, device.index or 0
    )
    req = reader.submit_read(fd, gbuf, meta.header_length, size, 0)
    assert req > 0
    assert reader.wait_read(req) >= 0
    os.close(fd)
    return (meta, gbuf)


def test_device(fstcpp_log) -> None:
    with pytest.raises(ValueError, match="Unknown device type: aaaa"):
        Device.from_str("aaaa:0")
    with pytest.raises(ValueError, match="Invalid index: -xxx"):
        Device.from_str("cpu:-xxx")
    with pytest.raises(ValueError, match="Unknown device type: aaa"):
        Device.from_str("aaa")
    cuda = Device.from_str("cuda:4")
    assert cuda.type == DeviceType.CUDA
    assert cuda.index == 4
    cpu = Device(DeviceType.CPU, None)
    assert cpu.type == DeviceType.CPU and cpu.index == None


def test_framework(fstcpp_log, framework) -> None:
    t = framework.get_empty_tensor([1], DType.F16, Device.from_str("cpu"))
    with pytest.raises(Exception):
        framework.is_equal(t, [float(0.0)])
    with pytest.raises(Exception):
        framework.get_process_group(int(0))
    # Test that get_cuda_ver() returns a string with platform prefix
    cuda_ver = framework.get_cuda_ver()
    assert isinstance(cuda_ver, str)
    # Should be "hip-X.Y.Z", "cuda-X.Y", or "0.0"
    assert (
        cuda_ver.startswith("hip-") or cuda_ver.startswith("cuda-") or cuda_ver == "0.0"
    )

    # Verify it matches what torch reports
    if framework.get_name() == "pytorch":
        import torch

        if torch.cuda.is_available():
            if hasattr(torch.version, "hip") and torch.version.hip:
                assert cuda_ver.startswith("hip-")
                assert str(torch.version.hip) in cuda_ver
            else:
                assert cuda_ver.startswith("cuda-")
                assert str(torch.version.cuda) in cuda_ver
        else:
            assert cuda_ver == "0.0"

    if cuda_ver.startswith("cuda-"):
        assert fstcpp.is_cuda_found()
    elif cuda_ver.startswith("hip-"):
        assert fstcpp.is_hip_found()


def test_get_framework_fail(fstcpp_log) -> None:
    from fastsafetensors.frameworks import get_framework_op

    with pytest.raises(Exception, match="Unknown framework name"):
        get_framework_op("aaaaa")


def make_header_bytes(s: str):
    header = s.encode("utf-8")
    n = len(header)
    return n.to_bytes(8, byteorder="little", signed=False) + header


def test_from_buffer_header_too_small(framework):
    with pytest.raises(Exception, match="HeaderTooSmall"):
        SafeTensorsMetadata.from_buffer(
            buf=0, buffer_len=4, filename="testfile", framework=framework
        )


def test_from_buffer_header_too_large(monkeypatch, framework):
    def fake_read_buffer(buf, size):
        return (100_000_001).to_bytes(8, "little")

    monkeypatch.setattr(fstcpp, "read_buffer", fake_read_buffer)

    with pytest.raises(Exception, match="HeaderTooLarge"):
        SafeTensorsMetadata.from_buffer(
            buf=0, buffer_len=1024, filename="testfile", framework=framework
        )


def test_from_buffer_invalid_header_length(monkeypatch, framework):
    def fake_read_buffer(buf, size):
        return (100).to_bytes(8, "little")

    monkeypatch.setattr(fstcpp, "read_buffer", fake_read_buffer)

    with pytest.raises(Exception, match="InvalidHeaderLength"):
        SafeTensorsMetadata.from_buffer(
            buf=0, buffer_len=50, filename="testfile", framework=framework
        )


def test_from_buffer_success(monkeypatch, framework):
    json_str = '{"__metadata__": {"data_offsets": [0, 123]}}'
    header_bytes = make_header_bytes(json_str)
    buf_data = header_bytes

    def fake_read_buffer(buf, size):
        return buf_data[buf : buf + size]

    monkeypatch.setattr(fstcpp, "read_buffer", fake_read_buffer)

    meta = SafeTensorsMetadata.from_buffer(
        buf=0, buffer_len=len(buf_data), filename="goodfile", framework=framework
    )
    assert isinstance(meta, SafeTensorsMetadata)


def test_load_metadata_and_dlpack(fstcpp_log, input_files, framework) -> None:
    print("test_load_metadata_and_dlpack")
    assert len(input_files) > 0
    device, _ = get_and_check_device(framework)
    for input_file in input_files:
        expected_tensors = load_safetensors_file(input_files[0], device, framework)
        meta, gbuf = run_nogds_file_read(input_file, framework)
        assert meta.header_length > 0
        assert meta.size_bytes > 0
        assert len(meta.tensors) > 0
        printed = False
        for name, actual_meta in sorted(meta.tensors.items(), key=lambda x: x[0]):
            dst_dev_ptr = gbuf.get_base_address() + actual_meta.data_offsets[0]
            wdtype = framework.as_workaround_dtype(actual_meta.dtype)
            cu_buf = from_cuda_buffer(
                dst_dev_ptr, actual_meta.shape, actual_meta.strides, wdtype, device
            )
            actual = framework.from_dlpack(cu_buf, device, wdtype)
            if wdtype != actual_meta.dtype:
                actual = actual.view(actual_meta.dtype)
            exp = expected_tensors[name]
            assert framework.is_equal(actual, exp)
            if not printed:
                print(actual_meta.__repr__())
                printed = True
        framework.free_tensor_memory(gbuf, device)
        assert framework.get_mem_used() == 0
        assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == 0


def test_set_debug_log() -> None:
    fstcpp.set_debug_log(False)
    assert True


def test_get_alignment_size() -> None:
    assert fstcpp.get_alignment_size() == 4096


def test_init_gds(fstcpp_log) -> None:
    assert fstcpp.init_gds() == 0


def test_close_gds(fstcpp_log) -> None:
    assert fstcpp.close_gds() == 0


def test_get_device_pci_bus(fstcpp_log) -> None:
    bus = fstcpp.get_device_pci_bus(0)
    if not is_gpu_found():
        assert bus == ""
    else:
        print(f"bus for gpu:0: {bus}")
        assert len(bus) > 0


def test_set_numa_node(fstcpp_log) -> None:
    assert fstcpp.set_numa_node(0) == 0


def test_alloc_gds_buffer(fstcpp_log, framework) -> None:
    print("test_alloc_gds_buffer")
    device, _ = get_and_check_device(framework)
    gbuf = framework.alloc_tensor_memory(1024, device)
    addr = gbuf.get_base_address()
    assert addr != 0
    framework.free_tensor_memory(gbuf, device)


def test_cufile_register_deregister(fstcpp_log, framework) -> None:
    print("test_cufile_register_deregister")
    device, _ = get_and_check_device(framework)
    gbuf = framework.alloc_tensor_memory(1024, device)
    assert gbuf.cufile_register(0, 256) == 0
    assert gbuf.cufile_register(256, 1024 - 256) == 0
    assert gbuf.cufile_deregister(0) == 0
    assert gbuf.cufile_deregister(256) == 0
    framework.free_tensor_memory(gbuf, device)


def test_memmove(fstcpp_log, framework) -> None:
    print("test_memmove")
    device, _ = get_and_check_device(framework)
    gbuf = framework.alloc_tensor_memory(1024, device)
    tmp = framework.alloc_tensor_memory(1024, device)
    assert gbuf.memmove(0, 12, tmp, 256 * 3) == 0
    # Confuse about this test : gbuf.memmove(0, 12, tmp, 1024)
    # I think this test should start copying a section of 1024 memory
    # from the position of gbuf+12 to the position of gbuf+0.
    # However, this piece of memory itself is only 1024.
    # After offsetting by 12, there is no 1024 left in the remaining memory.
    # This part really puzzles me. So I change the moving size to 256*3 (<1024)
    framework.free_tensor_memory(gbuf, device)
    framework.free_tensor_memory(tmp, device)
    assert framework.get_mem_used() == 0


def test_nogds_file_reader(fstcpp_log, input_files, framework) -> None:
    print("test_nogds_file_reader")
    flags = os.O_RDONLY
    if sys.platform == "win32" and hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(input_files[0], flags, 0o644)
    s = os.fstat(fd)
    assert fd > 0
    device, dev_is_gpu = get_and_check_device(framework)
    gbuf = framework.alloc_tensor_memory(s.st_size, device)
    reader = fstcpp.nogds_file_reader(
        False, 256 * 1024, 4, dev_is_gpu, device.index or 0
    )
    step = s.st_size // 4
    reqs = []
    off = 0
    while off < s.st_size:
        l = step
        if off + l > s.st_size:
            l = s.st_size - off
        if 256 * 1024 * 1024 < l:
            l = 256 * 1024 * 1024
        req = reader.submit_read(fd, gbuf, off, l, off)
        assert req > 0
        reqs.append(req)
        off += l
    for req in reqs:
        assert reader.wait_read(req) > 0
    os.close(fd)
    framework.free_tensor_memory(gbuf, device)
    del reader
    assert framework.get_mem_used() == 0
    assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == 0


def test_NoGdsFileCopier(fstcpp_log, input_files, framework) -> None:
    print("test_NoGdsFileCopier")
    meta = SafeTensorsMetadata.from_file(input_files[0], framework)
    device, dev_is_gpu = get_and_check_device(framework)
    reader = fstcpp.nogds_file_reader(
        False, 256 * 1024, 4, dev_is_gpu, device.index or 0
    )
    copier = NoGdsFileCopier(meta, device, reader, framework)
    gbuf = copier.submit_io(False, 10 * 1024 * 1024 * 1024)
    tensors = copier.wait_io(gbuf)
    for key, exp in load_safetensors_file(input_files[0], device, framework).items():
        actual = tensors[key]
        assert framework.is_equal(actual, exp)
    framework.free_tensor_memory(gbuf, device)
    del copier
    del reader
    assert framework.get_mem_used() == 0
    assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == 0


@pytest.mark.skipif(
    sys.platform == "win32", reason="per-worker descriptors are Linux-only"
)
def test_NoGdsFileCopier_fd_per_thread(fstcpp_log, input_files, framework) -> None:
    # Workers reopen the checkpoint through /proc/self/fd so each reads through
    # its own open file description. Small bounce buffers spread one file over
    # many blocks so every worker takes part.
    fds_before = len(os.listdir("/proc/self/fd"))
    meta = SafeTensorsMetadata.from_file(input_files[0], framework)
    device, dev_is_gpu = get_and_check_device(framework)
    reader = fstcpp.nogds_file_reader(
        False, 64, 4, dev_is_gpu, device.index or 0, fd_per_thread=True
    )
    copier = NoGdsFileCopier(meta, device, reader, framework)
    gbuf = copier.submit_io(False, 10 * 1024 * 1024 * 1024)
    tensors = copier.wait_io(gbuf)
    for key, exp in load_safetensors_file(input_files[0], device, framework).items():
        assert framework.is_equal(tensors[key], exp)
    framework.free_tensor_memory(gbuf, device)
    del copier
    del reader
    gc.collect()
    # The private descriptors close with their request.
    assert len(os.listdir("/proc/self/fd")) == fds_before
    assert framework.get_mem_used() == 0
    assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == 0


@pytest.mark.skipif(
    sys.platform == "win32", reason="per-worker descriptors are Linux-only"
)
def test_nogds_fd_per_thread_closes_when_request_completes(
    fstcpp_log, input_files, framework
) -> None:
    # With allow_inflight, tensor access waits through wait_read_prefix() and a
    # finished request stays registered until wait_read(). Its private
    # descriptors must close when its last block completes, not when it is
    # removed, or a load with many ranges runs out of descriptors (EMFILE).
    import time

    fd = os.open(input_files[0], os.O_RDONLY)
    size = os.fstat(fd).st_size
    device, dev_is_gpu = get_and_check_device(framework)
    gbuf = framework.alloc_tensor_memory(size, device)
    reader = fstcpp.nogds_file_reader(
        False, 64, 4, dev_is_gpu, device.index or 0, fd_per_thread=True
    )
    open_fds = lambda: len(os.listdir("/proc/self/fd"))  # noqa: E731
    baseline = open_fds()
    try:
        step = max(1, size // 64)
        reqs = []
        for off in range(0, size, step):
            length = min(step, size - off)
            reqs.append((reader.submit_read(fd, gbuf, off, length, off, True), length))
        for req, length in reqs:
            assert reader.wait_read_prefix(req, length) == length
        # Closing happens just after the last block is published.
        deadline = time.monotonic() + 5
        while open_fds() > baseline and time.monotonic() < deadline:
            time.sleep(0.01)
        assert open_fds() == baseline, "completed requests still hold descriptors"
        for req, _ in reqs:
            assert reader.wait_read(req) > 0
    finally:
        del reader
        os.close(fd)
        framework.free_tensor_memory(gbuf, device)


@pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="needs O_DIRECT")
@pytest.mark.parametrize(
    "fstype, odirect, bbuf, fd_env, expected",
    [
        # direct reads from a network filesystem: large buffer + private fds
        ("nfs4", "1", None, None, (256 * 1024, True)),
        ("lustre", "1", None, None, (256 * 1024, True)),
        # network filesystem read buffered (the default policy): unchanged
        ("nfs4", None, None, None, (16 * 1024, False)),
        # local filesystem: unchanged
        ("ext4", None, None, None, (16 * 1024, False)),
        ("xfs", "1", None, None, (16 * 1024, False)),
        # an explicit buffer size wins; the env var forces the descriptors
        ("nfs4", "1", 1024, None, (1024, True)),
        ("nfs4", "1", None, "0", (256 * 1024, False)),
        ("ext4", None, None, "1", (16 * 1024, True)),
    ],
)
def test_nogds_reader_options(monkeypatch, fstype, odirect, bbuf, fd_env, expected):
    import fastsafetensors.common as common
    from fastsafetensors.copier.nogds import nogds_reader_options

    monkeypatch.setattr(common, "get_fs_type", lambda path, *a, **k: fstype)
    for name, value in (
        ("FASTSAFETENSORS_ODIRECT", odirect),
        ("FASTSAFETENSORS_FD_PER_THREAD", fd_env),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert nogds_reader_options("/ckpt/model.safetensors", bbuf) == expected


@pytest.mark.skipif(sys.platform == "win32", reason="cuFile GDS is Linux-only")
def test_GdsFileCopier(fstcpp_log, input_files, framework) -> None:
    print("test_GdsFileCopier")
    meta = SafeTensorsMetadata.from_file(input_files[0], framework)
    device, dev_is_gpu = get_and_check_device(framework)
    reader = fstcpp.gds_file_reader(4, dev_is_gpu, device.index or 0)
    copier = GdsFileCopier(meta, device, reader, framework)
    gbuf = copier.submit_io(False, 10 * 1024 * 1024 * 1024)
    tensors = copier.wait_io(gbuf)
    for key, exp in load_safetensors_file(input_files[0], device, framework).items():
        actual = tensors[key]
        assert framework.is_equal(actual, exp)
    framework.free_tensor_memory(gbuf, device)
    del reader
    assert framework.get_mem_used() == 0
    assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == 0


def _fgds_available() -> bool:
    """Check if libfgds.so can be loaded without raising."""
    try:
        from fastsafetensors import cpp as fstcpp

        # FGDS symbols are resolved on demand by load_fgds_library(); the
        # classes always exist in the cpp extension, but is_fgds_found()
        # reports whether libfgds.so was actually loaded. Probe it here so a
        # present libfgds.so is detected (other copiers never load it).
        fstcpp.load_fgds_library()
        return fstcpp.is_fgds_found()
    except Exception:
        return False


def test_FgdsFileCopier(fstcpp_log, input_files, framework) -> None:
    print("test_FgdsFileCopier")
    if not is_gpu_found():
        pytest.skip("FGDS requires a GPU")
    if not _fgds_available():
        pytest.skip("libfgds.so is not available on this system")
    from fastsafetensors import cpp as fstcpp

    device, dev_is_gpu = get_and_check_device(framework)
    device_id = get_fgds_device_id(device)

    # Open the FGDS driver for this device before registering memory and
    # issuing DMA. The factory (new_fgds_file_copier) does this via
    # init_fgds(); this test constructs FgdsFileCopier directly, so it must
    # init/close explicitly (fgds_read faults if the driver was never opened).
    if fstcpp.init_fgds(device_id) != 0:
        pytest.skip("init_fgds failed: FGDS driver cannot be opened")
    try:
        meta = SafeTensorsMetadata.from_file(input_files[0], framework)
        reader = fstcpp.fgds_file_reader(4, device_id)
        copier = FgdsFileCopier(meta, device, reader, framework, max_threads=4)
        gbuf = copier.submit_io(False, 10 * 1024 * 1024 * 1024)
        tensors = copier.wait_io(gbuf)
        for key, exp in load_safetensors_file(
            input_files[0], device, framework
        ).items():
            actual = tensors[key]
            assert framework.is_equal(actual, exp)
        framework.free_tensor_memory(gbuf, device)
        del copier
        del reader
        assert framework.get_mem_used() == 0
        assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == 0
    finally:
        fstcpp.close_fgds(device_id)


def _skip_if_not_pytorch(framework: FrameworkOpBase) -> None:
    if framework.get_name() != "pytorch":
        pytest.skip(
            "UnifiedMemCopier requires a framework implementing mmap_file_pinned"
        )


def test_UnifiedMemCopier(fstcpp_log, input_files, framework, monkeypatch) -> None:
    print("test_UnifiedMemCopier")
    _skip_if_not_pytorch(framework)
    import ctypes

    import torch

    meta = SafeTensorsMetadata.from_file(input_files[0], framework)
    device, dev_is_gpu = get_and_check_device(framework)

    if not dev_is_gpu:
        # Stand in for the CUDA-only primitives so the flow can run on CPU CI.
        monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)

        def fake_memcpy_h2d_async(dst, src, size):
            ctypes.memmove(dst, src, size)
            return 0

        monkeypatch.setattr(fstcpp, "memcpy_h2d_async", fake_memcpy_h2d_async)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    # This test exercises the mmap + pin_memory flow; disable the O_DIRECT
    # fast path so the monkeypatched primitives are actually used.
    monkeypatch.setenv("FASTSAFETENSORS_DMA_THREADS", "0")
    copier = UnifiedMemCopier(meta, device, framework)
    gbuf = copier.submit_io(False, 10 * 1024 * 1024 * 1024)
    tensors = copier.wait_io(gbuf)
    for key, exp in load_safetensors_file(input_files[0], device, framework).items():
        actual = tensors[key]
        assert framework.is_equal(actual, exp)
    # Lifecycle: pinned mmap references released in wait_io
    assert copier._pinned == []
    framework.free_tensor_memory(gbuf, device)
    assert framework.get_mem_used() == 0
    assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == 0


def test_UnifiedMemCopier_cuda_error(
    fstcpp_log, input_files, framework, monkeypatch
) -> None:
    print("test_UnifiedMemCopier_cuda_error")
    _skip_if_not_pytorch(framework)
    import torch

    meta = SafeTensorsMetadata.from_file(input_files[0], framework)
    device, _ = get_and_check_device(framework)

    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(fstcpp, "memcpy_h2d_async", lambda dst, src, size: 99)

    # Error injection targets the pin path; the O_DIRECT fast path would
    # succeed and never hit the monkeypatched memcpy.
    monkeypatch.setenv("FASTSAFETENSORS_DMA_THREADS", "0")
    copier = UnifiedMemCopier(meta, device, framework)
    with pytest.raises(RuntimeError, match="99"):
        copier.submit_io(False, 10 * 1024 * 1024 * 1024)
    # gbuf must be freed and the pinned mmap ref released on error
    assert framework.get_mem_used() == 0
    assert copier._pinned == []


@pytest.mark.parametrize(
    "env,device_name,expected",
    [
        ("1", "", True),
        ("0", "NVIDIA GB10 Tegra Blackwell", False),
        (None, "", False),  # no device available
        (None, "NVIDIA A100-SXM4", False),
        (None, "NVIDIA GB10 Tegra Blackwell", True),
    ],
)
def test_is_unified_memory_system(
    monkeypatch, framework, env, device_name, expected
) -> None:
    if env is None:
        monkeypatch.delenv("FASTSAFETENSORS_UNIFIED_MEM", raising=False)
    else:
        monkeypatch.setenv("FASTSAFETENSORS_UNIFIED_MEM", env)
    monkeypatch.setattr(framework, "get_device_name", lambda idx: device_name)
    assert is_unified_memory_system(framework) is expected
    if env is None:
        # without a framework, only the environment override can enable it
        assert is_unified_memory_system(None) is False


@pytest.mark.parametrize(
    "device_str,nogds,use_fgds,unified_env,copier_type,expected_type",
    [
        ("cuda:0", True, False, "1", None, "unified"),  # opt-in on GPU
        ("cuda:0", True, False, "0", None, "nogds"),  # opt-out on GPU
        ("cpu", True, False, "1", None, "nogds"),  # CPU skips unified even with env
        (
            "cuda:0",
            False,
            False,
            "1",
            None,
            "dstorage" if sys.platform == "win32" else "gds",
        ),  # Windows uses DirectStorage; other platforms use GDS
        ("cuda:0", False, True, "0", None, "fgds"),  # use_fgds=True picks fgds
        ("cpu", False, True, "0", None, "fgds"),  # use_fgds=True on CPU selects fgds
        (
            "cuda:0",
            True,
            True,
            "0",
            None,
            "nogds",
        ),  # nogds=True takes precedence over use_fgds
        ("cuda:0", True, True, "1", "nogds", "nogds"),
        ("cuda:0", True, True, "0", "unified", "unified"),
        ("cuda:0", True, True, "1", "custom", "custom"),
    ],
)
def test_SafeTensorsFileLoader_copier_selection(
    framework,
    monkeypatch,
    device_str,
    nogds,
    use_fgds,
    unified_env,
    copier_type,
    expected_type,
) -> None:
    _skip_if_not_pytorch(framework)
    import fastsafetensors.loader as loader_mod

    monkeypatch.setenv("FASTSAFETENSORS_UNIFIED_MEM", unified_env)

    captured = {}

    def spy_create_copier_constructor(copier_type, device, **kwargs):
        captured["copier_type"] = copier_type
        return lambda metadata, device, framework: None

    monkeypatch.setattr(
        loader_mod, "create_copier_constructor", spy_create_copier_constructor
    )
    monkeypatch.setattr(loader_mod, "select_copier", lambda name, *a, **kw: name)

    SafeTensorsFileLoader(
        pg=SingleGroup(),
        device=device_str,
        framework=framework.get_name(),
        nogds=nogds,
        use_fgds=use_fgds,
        copier_type=copier_type,
    )
    assert captured["copier_type"] == expected_type


@pytest.mark.parametrize(
    "requested,device_name,gds_choice,expected",
    [
        ("nogds", "cpu", None, "nogds"),
        ("nogds", "cuda:0", None, "nogds"),
        ("gds", "cpu", "nogds", "nogds"),
        ("gds", "cuda:0", "nogds", "nogds"),
        ("gds", "cuda:0", "unified", "unified"),
        ("gds", "cuda:0", "gds", "gds"),
    ],
)
def test_selection_invokes_only_resolved_factory(
    monkeypatch, requested, device_name, gds_choice, expected
):
    from fastsafetensors import loader
    from fastsafetensors.copier import registry

    device = Device.from_str(device_name)
    options = dict(
        framework=object(),
        max_threads=3,
        bbuf_size_kb=321,
        device_memory_budget=12345,
        custom=True,
    )
    selections = []
    factories = []
    result = object()

    def select(actual_device, **kwargs):
        assert actual_device is device
        assert kwargs == options
        selections.append("gds")
        return gds_choice == "gds"

    def factory(name):
        def make(device, **kwargs):
            assert device == Device.from_str(device_name)
            assert kwargs == options
            factories.append(name)
            return result

        return make

    monkeypatch.setitem(registry._copier_init_checks, "gds", select)
    monkeypatch.setitem(registry._copier_init_checks, "nogds", lambda *a, **kw: True)
    monkeypatch.setattr(
        "fastsafetensors.copier.unified.is_unified_memory_system",
        lambda framework: gds_choice == "unified",
    )
    for name in ("nogds", "gds", "unified"):
        monkeypatch.setitem(registry._copier_registry, name, factory(name))
        monkeypatch.setitem(
            registry._copier_library_loaders, name, lambda *a, **kw: None
        )
        monkeypatch.setitem(
            registry._copier_init_checks,
            name,
            select if name == "gds" else lambda *a, **kw: True,
        )
    selected = loader.select_copier(requested, device, **options)
    assert registry.create_copier_constructor(selected, device, **options) is result
    assert factories == [expected]
    assert selections == (["gds"] if requested == "gds" else [])


@pytest.mark.parametrize("requested", ["gds", "fgds", "dstorage", "custom"])
@pytest.mark.parametrize("available", [False, True])
def test_loader_resolves_backend_before_constructing(
    framework, monkeypatch, requested, available
):
    import fastsafetensors.loader as loader

    calls = []
    result = lambda metadata, device, framework: None

    def check(name, device, **options):
        calls.append(("check", name))
        assert options["framework"] is framework
        assert options["device_memory_budget"] == 12345
        return available if name == requested else True

    def construct(copier_type, device, **options):
        calls.append(("factory", copier_type))
        assert options["device_memory_budget"] == 12345
        return result

    monkeypatch.setattr(
        "fastsafetensors.copier.registry.load_and_init_and_check_copier", check
    )
    monkeypatch.setattr(loader, "create_copier_constructor", construct)
    if not available and requested == "custom":
        with pytest.raises(RuntimeError, match="custom.*unavailable"):
            loader.BaseSafeTensorsFileLoader(
                None,
                Device(),
                requested,
                framework=framework.get_name(),
                device_memory_budget=12345,
                set_numa=False,
            )
        assert calls == [("check", requested)]
    else:
        instance = loader.BaseSafeTensorsFileLoader(
            None,
            Device(),
            requested,
            framework=framework.get_name(),
            device_memory_budget=12345,
            set_numa=False,
        )
        expected = requested if available else "nogds"
        assert instance.copier_constructor is result
        assert calls == [("check", requested)] + (
            [] if available else [("check", "nogds")]
        ) + [("factory", expected)]


def test_loader_does_not_fallback_on_initialization_error(monkeypatch):
    import fastsafetensors.loader as loader

    def invalid(*args, **kwargs):
        raise ValueError("invalid configuration")

    monkeypatch.setattr(
        "fastsafetensors.copier.registry.load_and_init_and_check_copier", invalid
    )
    with pytest.raises(ValueError, match="invalid configuration"):
        loader.select_copier("gds", Device())


def test_copier_availability_does_not_construct_and_errors_propagate(monkeypatch):
    from fastsafetensors.copier import registry

    calls = []

    def probe(device, **kwargs):
        calls.append("probe")
        return False

    def forbidden(device, **kwargs):
        pytest.fail("unavailable backend must not be constructed")

    monkeypatch.setitem(registry._copier_registry, "_unavailable", forbidden)
    monkeypatch.setitem(registry._copier_init_checks, "_unavailable", probe)
    assert not registry.load_and_init_and_check_copier("_unavailable", Device())
    assert calls == ["probe"]

    def invalid(*args, **kwargs):
        raise ValueError("invalid configuration")

    monkeypatch.setitem(registry._copier_init_checks, "_unavailable", invalid)
    with pytest.raises(ValueError, match="invalid configuration"):
        registry.load_and_init_and_check_copier("_unavailable", Device())


def test_nogds_availability_initializes_runtime_before_gpu_check(monkeypatch):
    from fastsafetensors.copier import nogds, registry

    calls = []
    monkeypatch.setattr(
        "fastsafetensors.copier.base.load_library_func", lambda fw: calls.append("load")
    )

    def gpu_missing():
        assert calls == ["load"]
        calls.append("gpu")
        return False

    monkeypatch.setattr(nogds, "is_gpu_found", gpu_missing)
    with pytest.raises(Exception, match="GPU runtime library not found"):
        registry.load_and_init_and_check_copier("nogds", Device.from_str("cuda:0"))
    assert calls == ["load", "gpu"]
    calls.clear()
    assert registry.load_and_init_and_check_copier("nogds", Device())
    assert calls == ["load"]


def test_unified_init_and_check_loads_runtime_without_constructing(monkeypatch):
    from fastsafetensors.copier import registry

    calls = []
    monkeypatch.setattr(
        "fastsafetensors.copier.base.load_library_func", lambda fw: calls.append(fw)
    )
    monkeypatch.setitem(
        registry._copier_registry,
        "unified",
        lambda *a, **kw: pytest.fail("check must not construct a factory"),
    )
    framework = object()
    assert registry.load_and_init_and_check_copier(
        "unified", Device(), framework=framework
    )
    assert calls == [framework]


@pytest.mark.parametrize("loaded", [False, True])
def test_copier_library_load_precedes_check_and_factory(monkeypatch, loaded):
    from fastsafetensors.copier import registry

    calls = []
    result = object()
    monkeypatch.setitem(
        registry._copier_library_loaders,
        "_ordered",
        lambda *a, **kw: calls.append("load") or loaded,
    )
    monkeypatch.setitem(
        registry._copier_init_checks,
        "_ordered",
        lambda *a, **kw: calls.append("check") or True,
    )
    monkeypatch.setitem(
        registry._copier_registry,
        "_ordered",
        lambda *a, **kw: calls.append("factory") or result,
    )
    if loaded:

        def make(device, **kwargs):
            calls.append("factory")
            return result

        wrapper = registry.register_copier_constructor(
            "_ordered",
            load_library=registry._copier_library_loaders["_ordered"],
            init_and_check=registry._copier_init_checks["_ordered"],
        )(make)
        assert registry.load_and_init_and_check_copier("_ordered", Device())
        assert wrapper(Device()) is result
        assert calls == ["load", "check", "factory"]
        calls.clear()
        assert registry.load_and_init_and_check_copier("_ordered", Device())
        assert registry.create_copier_constructor("_ordered", Device()) is result
        assert calls == ["load", "check", "factory"]
    else:
        assert not registry.load_and_init_and_check_copier("_ordered", Device())
        assert calls == ["load"]


def test_copier_factory_errors_do_not_trigger_fallback(monkeypatch):
    from fastsafetensors.copier import registry

    def fail(*args, **kwargs):
        raise RuntimeError("factory failed")

    monkeypatch.setitem(registry._copier_registry, "_available", fail)
    assert registry.load_and_init_and_check_copier("_available", Device())
    with pytest.raises(RuntimeError, match="factory failed"):
        registry.create_copier_constructor("_available", Device())


@pytest.mark.parametrize("entry", ["direct", "registry"])
def test_registered_factory_does_not_repeat_checks(monkeypatch, entry):
    from fastsafetensors.copier import registry

    for name in ("_copier_registry", "_copier_library_loaders", "_copier_init_checks"):
        monkeypatch.setattr(registry, name, dict(getattr(registry, name)))
    calls = []
    framework = object()
    device = Device.from_str("cuda:0")
    result = object()

    def load(device, **options):
        calls.append(("load", options))
        return False

    def check(device, **options):
        pytest.fail("failed load must skip check")

    def construct(device, framework, bbuf_size_kb=None, max_threads=16, **kwargs):
        options = dict(
            framework=framework,
            bbuf_size_kb=bbuf_size_kb,
            max_threads=max_threads,
            **kwargs,
        )
        calls.append(("factory", options))
        return result

    @registry.register_copier_constructor(
        "_selected", load_library=load, init_and_check=check
    )
    def make(device, framework, bbuf_size_kb=None, max_threads=16, **kwargs):
        return construct(device, framework, bbuf_size_kb, max_threads, **kwargs)

    options = dict(framework=framework, bbuf_size_kb=321, max_threads=7, custom=True)
    if entry == "direct":
        assert make(device, framework, 321, 7, custom=True) is result
    else:
        assert (
            registry.create_copier_constructor("_selected", device, **options) is result
        )
    assert calls == [("factory", options)]


def test_loader_skips_gds_init_when_device_node_missing(framework, monkeypatch) -> None:
    """When /dev/nvidia-fs0 is absent (Linux), loader selection must not
    call init_gds() (which invokes cuFileDriverOpen()), to avoid the libcufile
    bug that closes fd 0 in its error path. Instead it should fall back to the
    nogds copier without ever calling init_gds.
    """
    _skip_if_not_pytorch(framework)
    import fastsafetensors.copier.gds as gds_mod

    # Force Linux so the device-node check is exercised on every CI platform.
    monkeypatch.setattr(gds_mod.platform, "system", lambda: "Linux")

    # CPU device so the test runs on CI without GPU. The close(0) bug fires
    # in cuFileDriverOpen() regardless of device type, so the guard must
    # protect CPU paths too.
    device = Device(DeviceType.CPU, 0)

    # Simulate the half-configured GDS state: no /dev/nvidia-fs0.
    real_exists = os.path.exists

    def fake_exists(p):
        if p == "/dev/nvidia-fs0":
            return False
        return real_exists(p)

    monkeypatch.setattr(os.path, "exists", fake_exists)

    init_gds_called = []

    def spy_init_gds(framework=None):
        init_gds_called.append(True)

    monkeypatch.setattr(gds_mod, "init_gds", spy_init_gds)

    from fastsafetensors.loader import select_copier

    assert select_copier("gds", device, framework=framework) == "nogds"
    from fastsafetensors.copier.registry import create_copier_constructor

    construct = create_copier_constructor("nogds", device, framework=framework)

    assert len(init_gds_called) == 0, (
        "init_gds() was called despite /dev/nvidia-fs0 missing — "
        "this triggers the libcufile close(0) bug"
    )
    assert construct is not None


def test_loader_inits_gds_when_device_node_present(framework, monkeypatch) -> None:
    """When /dev/nvidia-fs0 exists, loader selection should call
    init_gds() as before (no behavior change for working GDS hosts).
    """
    _skip_if_not_pytorch(framework)
    import fastsafetensors.copier.gds as gds_mod

    # Force Linux so the device-node check is exercised on every CI platform.
    monkeypatch.setattr(gds_mod.platform, "system", lambda: "Linux")

    # CPU device so the test runs on CI without GPU.
    device = Device(DeviceType.CPU, 0)

    real_exists = os.path.exists

    def fake_exists(p):
        if p == "/dev/nvidia-fs0":
            return True
        return real_exists(p)

    monkeypatch.setattr(os.path, "exists", fake_exists)

    init_gds_called = []

    def spy_init_gds(framework=None):
        init_gds_called.append(True)

    monkeypatch.setattr(gds_mod, "init_gds", spy_init_gds)

    # Stub gds_file_reader so we don't depend on the real GDS subsystem
    # being initialised (init_gds is spied, not called).
    monkeypatch.setattr(gds_mod.fstcpp, "gds_file_reader", lambda *a, **kw: object())

    from fastsafetensors.loader import select_copier

    assert select_copier("gds", device, framework=framework) == "gds"
    gds_mod.new_gds_file_copier(device, framework=framework)
    assert (
        len(init_gds_called) == 1
    ), "init_gds() was not called despite /dev/nvidia-fs0 existing"


def test_loader_loads_gds_library_before_capability_checks(
    framework, monkeypatch
) -> None:
    _skip_if_not_pytorch(framework)
    import fastsafetensors.copier.gds as gds_mod

    calls = []

    monkeypatch.setattr(gds_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(gds_mod.os.path, "exists", lambda path: True)
    monkeypatch.setattr(
        gds_mod, "load_library_func", lambda framework: calls.append("load")
    )

    def is_gpu_found():
        assert calls == ["load"]
        calls.append("gpu")
        return True

    def is_gds_supported(device_id):
        assert calls == ["load", "gpu"]
        calls.append("gds")
        return 1

    def is_cufile_found():
        assert calls == ["load", "gpu", "gds"]
        calls.append("cufile")
        return True

    monkeypatch.setattr(gds_mod, "is_gpu_found", is_gpu_found)
    monkeypatch.setattr(gds_mod.fstcpp, "is_gds_supported", is_gds_supported)
    monkeypatch.setattr(gds_mod.fstcpp, "is_cufile_found", is_cufile_found)
    monkeypatch.setattr(gds_mod, "init_gds", lambda framework: calls.append("init"))
    monkeypatch.setattr(gds_mod.fstcpp, "gds_file_reader", lambda *args: object())

    device = Device(DeviceType.CUDA, 0)
    from fastsafetensors.loader import select_copier

    assert select_copier("gds", device, framework=framework) == "gds"
    gds_mod.new_gds_file_copier(device, framework=framework)

    assert calls == ["load", "gpu", "gds", "cufile", "init"]


def test_gds_init_and_check_retries_failure_and_initializes_once(monkeypatch):
    from fastsafetensors.copier import gds

    results = iter([1, 0])
    calls = []

    def initialize():
        calls.append("init")
        return next(results)

    monkeypatch.setattr(gds, "_inited_gds", False)
    monkeypatch.setattr(gds, "load_library_func", lambda framework: None)
    monkeypatch.setattr(gds.fstcpp, "is_hip_found", lambda: True)
    monkeypatch.setattr(gds.fstcpp, "init_gds", initialize)
    with pytest.raises(Exception, match=r"\[FAIL\] init_gds\(\)"):
        gds.init_and_check_gds(Device())
    assert not gds._inited_gds
    assert gds.init_and_check_gds(Device())
    assert gds._inited_gds
    assert gds.init_and_check_gds(Device())
    assert calls == ["init", "init"]


def test_SafeTensorsFileLoader(fstcpp_log, input_files, framework) -> None:
    device, _ = get_and_check_device(framework)
    if framework.get_name() == "pytorch":
        import torch

        data_type = DType.F16
        data_type_real = torch.float16
    elif framework.get_name() == "paddle":
        # There are some lack of accuracy in paddle.float16 (about 1e-4) in cpu.
        import paddle

        data_type = DType.F32
        data_type_real = paddle.float32
    else:
        raise NotImplementedError(
            f"Do not support the framework: {framework.get_name()}"
        )
    loader = SafeTensorsFileLoader(
        pg=SingleGroup(),
        device=device.as_str(),
        framework=framework.get_name(),
        nogds=False,
        debug_log=True,
    )
    loader.add_filenames({0: input_files})
    bufs = loader.copy_files_to_device(
        dtype=data_type, use_buf_register=True, max_copy_block_size=256 * 1024 * 1024
    )
    last_key = ""
    last_shape: List[int] = []
    for key, exp in load_safetensors_file(input_files[0], device, framework).items():
        exp = exp.to(dtype=data_type_real)
        actual = bufs.get_tensor_wrapped(key)
        assert framework.is_equal(actual, exp)
        last_key = key
        last_shape = list(exp.shape)
    if last_key != "":
        assert bufs.get_filename(last_key) == input_files[0]
        assert bufs.get_shape(last_key) == last_shape
        assert loader.get_shape(last_key) == last_shape
    with pytest.raises(ValueError):
        bufs.get_filename("aaaaaaaaaaaaa")
    bufs.close()
    loader.close()
    # The last-returned zero-copy tensor keeps its buffer alive past close()
    # under the shared-ownership contract; drop it before asserting release.
    del actual
    gc.collect()
    assert framework.get_mem_used() == 0
    assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == 0


def test_SafeTensorsFileLoaderNoGds(fstcpp_log, input_files, framework) -> None:
    device, _ = get_and_check_device(framework)
    loader = SafeTensorsFileLoader(
        pg=SingleGroup(),
        device=device.as_str(),
        framework=framework.get_name(),
        nogds=True,
        debug_log=True,
    )
    loader.add_filenames({0: input_files})
    bufs = loader.copy_files_to_device()
    key_dims = OrderedDict({key: -1 for key in loader.get_keys()})
    tensors = bufs.as_dict(key_dims)
    for key, exp in load_safetensors_file(input_files[0], device, framework).items():
        actual = tensors[key]
        assert framework.is_equal(actual, exp)
    bufs.close()
    loader.close()
    # as_dict returns zero-copy tensors; they keep the buffer alive past close()
    # until dropped (shared-ownership contract).
    del tensors, actual
    gc.collect()
    assert framework.get_mem_used() == 0
    assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == 0


def test_SafeTensorsFileLoader_fgds(fstcpp_log, input_files, framework) -> None:
    """End-to-end test exercising the FGDS copier via the public API.

    When libfgds.so is not available, the fgds constructor gracefully falls
    back to nogds, so this test runs in every environment and still validates
    tensor correctness.
    """
    device, _ = get_and_check_device(framework)
    loader = SafeTensorsFileLoader(
        pg=SingleGroup(),
        device=device.as_str(),
        framework=framework.get_name(),
        nogds=False,
        use_fgds=True,
        debug_log=True,
    )
    loader.add_filenames({0: input_files})
    bufs = loader.copy_files_to_device(use_buf_register=True)
    for key, exp in load_safetensors_file(input_files[0], device, framework).items():
        actual = bufs.get_tensor_wrapped(key)
        assert framework.is_equal(actual, exp)
    bufs.close()
    loader.close()
    assert framework.get_mem_used() > 0
    assert framework.is_equal(actual, exp)
    del actual
    assert framework.get_mem_used() == 0
    # When FGDS is truly active (Linux + libfgds.so present + GPU), no bounce
    # buffer is used. When it falls back to nogds (e.g. Windows or libfgds
    # missing), the nogds copier uses a bounce buffer, which is expected.
    if _fgds_available():
        assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == 0


def test_fastsafe_open_use_fgds(fstcpp_log, input_files, framework) -> None:
    """fastsafe_open must accept and forward use_fgds to the loader."""
    device, _ = get_and_check_device(framework)
    tensors = load_safetensors_file(input_files[0], device, framework)
    with fastsafe_open(
        input_files,
        device=device.as_str(),
        nogds=False,
        use_fgds=True,
        framework=framework.get_name(),
    ) as f:
        for k in f.keys():
            t = f.get_tensor_wrapped(k)
            assert framework.is_equal(t, tensors[k])
    assert framework.get_mem_used() > 0
    assert framework.is_equal(t, tensors[k])
    del t
    assert framework.get_mem_used() == 0
    if _fgds_available():
        assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == 0


def test_tensor_filter_hides_skipped_tensors(fstcpp_log, input_files, framework):
    device, _ = get_and_check_device(framework)
    meta = SafeTensorsMetadata.from_file(input_files[0], framework)

    kept = set(sorted(meta.tensors.keys())[::2])
    keep = lambda name: name in kept  # noqa: E731
    skipped = next(name for name in meta.tensors if name not in kept)

    loader = SafeTensorsFileLoader(
        pg=SingleGroup(),
        device=device.as_str(),
        framework=framework.get_name(),
        nogds=True,
    )
    loader.set_tensor_filter(keep)
    loader.add_filenames({0: [input_files[0]]})
    bufs = loader.copy_files_to_device()

    assert set(loader.get_keys()) == kept
    assert skipped not in bufs.key_to_rank_lidx
    with pytest.raises(ValueError):
        bufs.get_tensor(skipped)
    with pytest.raises(ValueError):
        bufs.get_filename(skipped)
    with pytest.raises(ValueError):
        loader.get_shape(skipped)

    bufs.close()
    loader.close()


def test_tensor_filter_iterate_weights_hides_skipped(
    fstcpp_log, input_files, framework
):
    device, _ = get_and_check_device(framework)
    meta = SafeTensorsMetadata.from_file(input_files[0], framework)

    kept = set(sorted(meta.tensors.keys())[::2])
    keep = lambda name: name in kept  # noqa: E731

    loader = ParallelLoader(
        pg=SingleGroup(),
        hf_weights_files=[input_files[0]],
        device=device.as_str(),
        nogds=True,
        framework=framework.get_name(),
        tensor_filter=keep,
        all_local=True,
    )
    yielded = {key for key, _t in loader.iterate_weights()}
    assert yielded == kept

    loader.close()
    assert framework.get_mem_used() == 0


def test_iterate_weights_early_close_releases_buffers(
    fstcpp_log, input_files, framework, capsys, monkeypatch
):
    monkeypatch.setenv("FASTSAFETENSORS_DEBUG", "true")
    device, _ = get_and_check_device(framework)
    loader = ParallelLoader(
        pg=SingleGroup(),
        hf_weights_files=input_files,
        device=device.as_str(),
        nogds=True,
        framework=framework.get_name(),
    )
    with closing(loader.iterate_weights()) as weights:
        _, tensor = next(weights)
        expected = tensor.clone()
        assert framework.get_mem_used() > 0
    assert framework.get_mem_used() == 0
    assert "iterate_weights closed early: 0 of" in capsys.readouterr().out
    # Default outputs are independent clones: they survive iterator close
    # without retaining the loader allocation.
    assert bool((tensor == expected).all())
    del tensor
    assert framework.get_mem_used() == 0

    loader.close()
    loader.close()


def test_loader_close_is_idempotent(fstcpp_log, framework):
    device, _ = get_and_check_device(framework)
    loader = SafeTensorsFileLoader(
        pg=SingleGroup(),
        device=device.as_str(),
        framework=framework.get_name(),
        nogds=True,
    )
    loader.close()
    loader.close()


def test_fastsafe_open(fstcpp_log, input_files, framework) -> None:
    device, _ = get_and_check_device(framework)

    def weight_iterator():
        with fastsafe_open(
            input_files,
            device=device.as_str(),
            nogds=True,
            debug_log=True,
            framework=framework.get_name(),
        ) as f:
            for k in f.keys():
                t = f.get_tensor_wrapped(k)
                yield k, t

    tensors = load_safetensors_file(input_files[0], device, framework)
    for k, t in weight_iterator():
        assert framework.is_equal(t, tensors[k])
    # The generator's context has closed, but the last yielded zero-copy tensor
    # is still bound here and keeps its buffer alive; drop it before the
    # release assertion below.
    del t, tensors
    gc.collect()

    with fastsafe_open(
        input_files[0],
        device=device.as_str(),
        nogds=True,
        framework=framework.get_name(),
    ) as f:
        for filename in f.metadata().keys():
            assert filename in input_files

    with fastsafe_open(
        {0: input_files},
        device=device.as_str(),
        nogds=True,
        framework=framework.get_name(),
    ) as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if framework.get_name() == "pytorch":
                import torch

                assert isinstance(t, torch.Tensor)
            elif framework.get_name() == "paddle":
                import paddle

                assert isinstance(t, paddle.Tensor)
            break
    # t is a zero-copy tensor that outlives the context; drop it before the
    # release assertion.
    del t
    gc.collect()
    assert framework.get_mem_used() == 0
    assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == 0


def _test_type(
    tmp_dir,
    dtype: DType,
    device: Device,
    framework: FrameworkOpBase,
    to_dtype: DType = DType.AUTO,
) -> None:
    filename = os.path.join(tmp_dir, f"a.safetensors")
    t0 = framework.randn((8, 16), device=device, dtype=DType.F32).to(dtype=dtype)
    if to_dtype is not DType.AUTO:
        t0 = t0.to(dtype=to_dtype)
    save_safetensors_file({f"a": t0.get_raw()}, filename, {"fst": "sample"}, framework)
    t2 = load_safetensors_file(filename, device, framework, to_dtype=to_dtype)
    with fastsafe_open(
        filenames=[filename],
        nogds=True,
        device=device.as_str(),
        framework=framework.get_name(),
        debug_log=True,
    ) as f:
        for key in f.keys():
            t1 = f.get_tensor_wrapped(key).clone().detach()
            assert framework.is_equal(t1, t2[key])
    assert framework.get_mem_used() == 0
    assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == 0


def test_int8(fstcpp_log, tmp_dir, framework) -> None:
    if not framework.support_fp8():
        pytest.skip("FP8 is not supported")
        return
    device, _ = get_and_check_device(framework)
    _test_type(tmp_dir, DType.I8, device, framework)


def test_float8_e5m2(fstcpp_log, tmp_dir, framework) -> None:
    if not framework.support_fp8():
        pytest.skip("FP8 is not supported")
        return
    device, _ = get_and_check_device(framework)
    _test_type(tmp_dir, DType.F8_E5M2, device, framework)


def test_float8_e4m3fn(fstcpp_log, tmp_dir, framework) -> None:
    if not framework.support_fp8():
        pytest.skip("FP8 is not supported")
        return
    device, _ = get_and_check_device(framework)
    _test_type(tmp_dir, DType.F8_E4M3, device, framework)


def test_float8_e4m3fn_to_int8(fstcpp_log, tmp_dir, framework) -> None:
    if not framework.support_fp8():
        pytest.skip("FP8 is not supported")
        return
    device, _ = get_and_check_device(framework)
    _test_type(tmp_dir, DType.F8_E4M3, device, framework, DType.I8)


def test_float4_e2m1fn_x2(fstcpp_log, tmp_dir, framework) -> None:
    """Test bit-exact round-trip for F4 (torch.float4_e2m1fn_x2).

    F4 is a packed FP4 format (two 4-bit values per byte, dtype string "F4" in
    safetensors) used for expert weight matrices in models like DeepSeek V4-Flash.

    The safetensors shape is in FP4-element count while torch.float4_e2m1fn_x2
    counts packed byte-pairs, so the PyTorch shape has half as many elements in
    the last dimension.  fastsafetensors handles the shape conversion internally.
    """
    if framework.get_name() != "pytorch":
        pytest.skip("F4 is only available in PyTorch")
        return
    import torch

    if not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("torch.float4_e2m1fn_x2 requires PyTorch 2.10+")
        return
    device, _ = get_and_check_device(framework)
    filename = os.path.join(tmp_dir, "f4.safetensors")
    # F4 tensors cannot be created via randn/cast; create via uint8 view.
    # Shape [8, 16] in FP4-element terms = shape [8, 8] in float4_e2m1fn_x2.
    u8 = torch.arange(64, dtype=torch.uint8, device=device.as_str()).reshape(8, 8)
    t0 = u8.view(torch.float4_e2m1fn_x2)
    save_safetensors_file({"a": t0}, filename, {"fst": "sample"}, framework)
    t_ref = load_safetensors_file(filename, device, framework)
    with fastsafe_open(
        filenames=[filename],
        nogds=True,
        device=device.as_str(),
        framework=framework.get_name(),
        debug_log=True,
    ) as f:
        for key in f.keys():
            t1 = f.get_tensor_wrapped(key).clone().detach()
            assert framework.is_equal(t1, t_ref[key])
    assert framework.get_mem_used() == 0
    assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == 0


def test_float4_native_shape_and_slices(framework) -> None:
    if framework.get_name() != "pytorch":
        pytest.skip("F4 is only available in PyTorch")
        return

    assert framework.get_native_shape(DType.F4, [8, 16]) == [8, 8]
    assert framework.get_native_shape(DType.F4, [16]) == [8]
    assert framework.get_storage_shape(DType.F4, [8, 16], [16, 1]) == ([64], [1])
    assert framework.get_native_slices(
        DType.F4, [8, 16], (slice(None, None, None), slice(4, 12, 1))
    ) == (slice(None, None, None), slice(2, 6, 1))
    implicit_last_dim = framework.get_native_slices(
        DType.F4, [8, 16], (slice(2, 6, 1),)
    )
    assert implicit_last_dim == (slice(2, 6, 1),)

    with pytest.raises(ValueError):
        framework.get_native_shape(DType.F4, [8, 15])
    with pytest.raises(ValueError):
        framework.get_storage_shape(DType.F4, [8, 15], [15, 1])
    with pytest.raises(ValueError):
        framework.get_native_slices(
            DType.F4, [8, 16], (slice(None, None, None), slice(3, 12, 1))
        )


def test_float8_e8m0fnu(fstcpp_log, tmp_dir, framework) -> None:
    """Test bit-exact round-trip for F8_E8M0 (torch.float8_e8m0fnu).

    F8_E8M0 is an unsigned 8-bit exponent-only format used as per-tile
    quantization scales in models like DeepSeek V4-Flash.  It has no mantissa
    bits, so ordinary randn -> cast is safe for creating test tensors.
    """
    if framework.get_name() != "pytorch":
        pytest.skip("F8_E8M0 is only available in PyTorch")
        return
    import torch

    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch.float8_e8m0fnu requires PyTorch 2.5+")
        return
    device, _ = get_and_check_device(framework)
    _test_type(tmp_dir, DType.F8_E8M0, device, framework)


def test_cpp_metrics(fstcpp_log, framework) -> None:
    device, _ = get_and_check_device(framework)
    exp_length = 0
    assert framework.get_mem_used() == exp_length

    gbuf = framework.alloc_tensor_memory(128, device)
    exp_length += 128
    assert framework.get_mem_used() == exp_length

    framework.free_tensor_memory(gbuf, device)
    exp_length -= 128
    assert framework.get_mem_used() == exp_length

    gbuf2 = framework.alloc_tensor_memory(1024, device)
    exp_length += 1024
    assert framework.get_mem_used() == exp_length

    gbuf3 = framework.alloc_tensor_memory(128, device)
    exp_length += 128
    assert framework.get_mem_used() == exp_length

    framework.free_tensor_memory(gbuf2, device)
    exp_length -= 1024
    assert framework.get_mem_used() == exp_length

    framework.free_tensor_memory(gbuf3, device)
    exp_length -= 128
    assert framework.get_mem_used() == exp_length

    assert exp_length == 0
    assert framework.get_mem_used() == 0


def test_tensor_frame_getitem() -> None:
    # Regression test: TensorFrame.__getitem__ must follow Python sequence
    # semantics. It used to add an extra +1 when converting negative indices
    # (frame[-1] addressed past the end of the dimension), undercount strided
    # slices by using floor instead of ceiling division, and raise NameError
    # for an empty tuple index.
    n, m = 5, 6

    def make_frame() -> TensorFrame:
        return TensorFrame(DType.F32, [n, m], [0, n * m * 4], [m, 1], [0, 0], False)

    ref = list(range(n))

    # integer indices: resulting offset must be the Python-normalized index
    for i in range(-n, n):
        got = make_frame()[i]
        assert got.shape == [1, m], f"frame[{i}]: shape={got.shape}"
        assert got.offsets[0] == ref[i], f"frame[{i}]: offsets={got.offsets}"
    for i in (n, -n - 1):
        with pytest.raises(IndexError):
            make_frame()[i]

    # slices: row offsets must match list slicing for every bound/step combo
    bounds = [None, -n - 2, -n, -2, -1, 0, 1, n - 2, n - 1, n, n + 2]
    steps = [None, 1, 2, 3, -1, -2]
    for start, stop, step in itertools.product(bounds, bounds, steps):
        sl = slice(start, stop, step)
        expected = ref[sl]
        got = make_frame()[sl]
        if len(expected) == 0:
            assert got.shape == [], f"frame[{sl}]: shape={got.shape}"
            continue
        assert got.shape[1] == m, f"frame[{sl}]: shape={got.shape}"
        row_step = got.strides[0] // m
        actual = [got.offsets[0] + k * row_step for k in range(got.shape[0])]
        assert actual == expected, f"frame[{sl}]: {actual} != {expected}"

    with pytest.raises(ValueError):
        make_frame()[::0]

    # empty tuple index returns the frame as-is instead of raising NameError
    got = make_frame()[()]
    assert got.shape == [n, m]
    assert got.offsets == [0, 0]
    assert got.strides == [m, 1]

    # multi-dimensional indexing
    got = make_frame()[1:-1, ::2]
    assert got.shape == [n - 2, m // 2]
    assert got.offsets == [1, 0]
    assert got.strides == [m, 2]


def test_get_multi_cols_multi_file_auto_free(fstcpp_log, tmp_dir, framework) -> None:
    # Regression test: when get_multi_cols() spans multiple files with
    # auto_mem_delete enabled, the per-tensor accounting must look up each
    # tensor's own file. It used to index rank_loaders with a leftover loop
    # variable, comparing against the wrong file's tensor count and freeing
    # the wrong device buffer.
    device, _ = get_and_check_device(framework)
    file_a = os.path.join(tmp_dir, "multicols_a.safetensors")
    file_b = os.path.join(tmp_dir, "multicols_b.safetensors")
    a0 = framework.randn((4, 8), device=device, dtype=DType.F32)
    b0 = framework.randn((4, 8), device=device, dtype=DType.F32)
    b1 = framework.randn((4, 8), device=device, dtype=DType.F32)
    save_safetensors_file({"a0": a0.get_raw()}, file_a, {"fst": "a"}, framework)
    save_safetensors_file(
        {"b0": b0.get_raw(), "b1": b1.get_raw()}, file_b, {"fst": "b"}, framework
    )

    loader = SafeTensorsFileLoader(
        SingleGroup(), device.as_str(), nogds=True, framework=framework.get_name()
    )
    try:
        loader.add_filenames({0: [file_a, file_b]})
        fb = loader.copy_files_to_device()
        # force the multi-rank auto-free accounting on a single-process group
        fb.auto_mem_delete = True

        out = fb.get_multi_cols(["a0", "b0"], dim=0)
        assert framework.is_equal(out[0:4], a0.get_raw())
        assert framework.is_equal(out[4:8], b0.get_raw())

        # file_a (lidx 0) is fully instantiated and must be freed; file_b
        # (lidx 1) still holds b1 and must keep its device buffer
        assert fb.rank_loaders[0][0].gbuf is None
        assert fb.rank_loaders[0][1].gbuf is not None

        out2 = fb.get_multi_cols(["b1"], dim=0)
        assert framework.is_equal(out2[0:4], b1.get_raw())
        assert fb.rank_loaders[0][1].gbuf is None

        fb.close()
    finally:
        loader.close()
    assert framework.get_mem_used() == 0


def test_as_dict_partial_request_close_frees_buffers(
    fstcpp_log, tmp_dir, framework
) -> None:
    # Regression test: as_dict() used to drop rank_loaders entirely when
    # auto_mem_delete was enabled, so files whose tensors were not all
    # requested kept their device buffers allocated forever (close() had
    # nothing left to free).
    device, _ = get_and_check_device(framework)
    filename = os.path.join(tmp_dir, "asdict_partial.safetensors")
    a0 = framework.randn((4, 8), device=device, dtype=DType.F32)
    a1 = framework.randn((4, 8), device=device, dtype=DType.F32)
    save_safetensors_file(
        {"a0": a0.get_raw(), "a1": a1.get_raw()}, filename, {"fst": "a"}, framework
    )

    loader = SafeTensorsFileLoader(
        SingleGroup(), device.as_str(), nogds=True, framework=framework.get_name()
    )
    try:
        loader.add_filenames({0: [filename]})
        fb = loader.copy_files_to_device()
        # force the multi-rank auto-free accounting on a single-process group
        fb.auto_mem_delete = True

        # request only a0; a1 keeps the file's buffer alive until close()
        tensors = fb.as_dict(OrderedDict([("a0", -1)]))
        assert framework.is_equal(tensors["a0"], a0.get_raw())
        assert fb.rank_loaders[0][0].gbuf is not None

        fb.close()
        # a0 is zero-copy; drop it so its shared buffer reference is released.
        del tensors
        gc.collect()
    finally:
        loader.close()
    assert framework.get_mem_used() == 0


def test_from_fd_short_reads(monkeypatch, tmp_dir, framework) -> None:
    # Regression test: from_fd() used to assume a single os.read() returns
    # all requested bytes; a short read truncated the header JSON.
    device, _ = get_and_check_device(framework)
    filename = os.path.join(tmp_dir, "short_read.safetensors")
    a0 = framework.randn((4, 8), device=device, dtype=DType.F32)
    save_safetensors_file({"a0": a0.get_raw()}, filename, {"fst": "a"}, framework)

    real_read = os.read

    def dribbling_read(fd: int, length: int) -> bytes:
        return real_read(fd, min(length, 3))

    monkeypatch.setattr(os, "read", dribbling_read)
    flags = os.O_RDONLY
    if sys.platform == "win32" and hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(filename, flags, 0o644)
    try:
        meta = SafeTensorsMetadata.from_fd(fd, filename, framework)
    finally:
        os.close(fd)
    assert "a0" in meta.tensors
    assert meta.tensors["a0"].shape == [4, 8]


def test_from_file_empty_metadata(tmp_dir, framework) -> None:
    # Regression test: a safetensors file whose header carries an empty
    # __metadata__: {} object must parse without raising. Previously,
    # __metadata__ was stripped only when truthy, so {} survived into the
    # tensor sort and raised KeyError: 'data_offsets' (see e.g. loading
    # MiniMaxAI/MiniMax-M3-MXFP8 via vLLM --load-format fastsafetensors).
    device, _ = get_and_check_device(framework)
    filename = os.path.join(tmp_dir, "empty_metadata.safetensors")
    a0 = framework.randn((4, 8), device=device, dtype=DType.F32)
    save_safetensors_file({"a0": a0.get_raw()}, filename, {}, framework)

    meta = SafeTensorsMetadata.from_file(filename, framework)
    assert "a0" in meta.tensors
    assert meta.tensors["a0"].shape == [4, 8]
    assert meta.metadata == {}


def test_no_module_level_torch_import_outside_frameworks() -> None:
    # Policy: framework-specific imports live behind the frameworks
    # abstraction. Only the torch backend (frameworks/_torch.py) may import
    # torch at module level; copiers and core modules must go through
    # FrameworkOpBase.
    import ast

    import fastsafetensors

    pkg_dir = os.path.dirname(fastsafetensors.__file__)
    allowed = {os.path.join("frameworks", "_torch.py")}

    def imports_torch(stmts) -> bool:
        for node in stmts:
            if isinstance(node, ast.Import):
                if any(a.name.split(".")[0] == "torch" for a in node.names):
                    return True
            elif isinstance(node, ast.ImportFrom):
                if node.module is not None and node.module.split(".")[0] == "torch":
                    return True
            elif isinstance(node, ast.Try):
                if imports_torch(node.body):
                    return True
        return False

    violations = []
    for root, _, files in os.walk(pkg_dir):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(root, name)
            rel = os.path.relpath(path, pkg_dir)
            if rel in allowed:
                continue
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=path)
            if imports_torch(tree.body):
                violations.append(rel)
    assert violations == [], f"module-level torch import found in: {violations}"


@pytest.fixture
def checkpoint(tmp_path, framework):
    if framework.get_name() != "pytorch":
        pytest.skip("PyTorch checkpoint fixtures")
    import torch
    from safetensors.torch import save_file

    files, expected = [], {}
    for shard in range(2):
        tensors = {
            f"s{shard}.t{i}": torch.arange(64, dtype=torch.float32) + shard * 100 + i
            for i in range(3)
        }
        path = str(tmp_path / f"shard{shard}.safetensors")
        save_file(tensors, path)
        files.append(path)
        expected.update(tensors)
    return files, expected


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not is_gpu_found():
        pytest.skip("GPU unavailable")
    return request.param


@pytest.mark.parametrize("mode", ["whole", "max_batch_bytes", "budget", "both"])
@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("queue_size", [-1, 1])
def test_pipeline_reads_each_header_once(
    checkpoint, device, monkeypatch, mode, filtered, queue_size
):
    import torch

    files, expected = checkpoint
    keep = (lambda name: not name.endswith("t1")) if filtered else None
    if keep is not None:
        expected = {name: tensor for name, tensor in expected.items() if keep(name)}
    calls = Counter()
    from_file = SafeTensorsMetadata.from_file

    def counted_from_file(cls, filename, fw):
        calls[filename] += 1
        return from_file(filename, fw)

    monkeypatch.setattr(
        SafeTensorsMetadata, "from_file", classmethod(counted_from_file)
    )
    kwargs = {}
    if mode in ("max_batch_bytes", "both"):
        kwargs["max_batch_bytes"] = 256
    if mode in ("budget", "both"):
        resident = sum(t.numel() * t.element_size() for t in expected.values())
        # Keep the same tight chunk budget on both discrete and unified GPUs.
        # The unified O_DIRECT reader also reserves a fixed pinned pool.
        with closing(SafeTensorsFileLoader(None, device=device, nogds=True)) as probe:
            copier = probe.copier_class
            kwargs["device_memory_budget"] = (
                resident
                + 512 * copier.chunk_transient_multiplier(files)
                + copier.fixed_device_overhead(files)
            )
    loader = ParallelLoader(
        None,
        files,
        device=device,
        nogds=True,
        use_tqdm_on_load=False,
        queue_size=queue_size,
        tensor_filter=keep,
        **kwargs,
    )
    try:
        if mode != "whole":
            assert len(loader.weight_files_batches) > len(files)
        with closing(loader.iterate_weights()) as weights:
            actual = dict(weights)
    finally:
        loader.close()
    assert calls == Counter({path: 1 for path in files})
    assert set(actual) == set(expected)
    for name, tensor in actual.items():
        assert torch.equal(tensor.cpu(), expected[name])
    assert not loader.loader._metadata_cache


def test_repeated_shard_reuses_one_header(checkpoint, device, monkeypatch):
    files, _ = checkpoint
    from_file = SafeTensorsMetadata.from_file
    calls = []

    def counted_from_file(cls, filename, fw):
        calls.append(filename)
        return from_file(filename, fw)

    monkeypatch.setattr(
        SafeTensorsMetadata, "from_file", classmethod(counted_from_file)
    )
    loader = ParallelLoader(
        None,
        [files[0], files[0]],
        device=device,
        nogds=True,
        max_batch_bytes=256,
        use_tqdm_on_load=False,
    )
    try:
        with closing(loader.iterate_weights()) as weights:
            assert len(list(weights)) == 6
    finally:
        loader.close()
    assert calls == [files[0]]


@pytest.mark.parametrize("chunked", [False, True])
def test_new_pipeline_refreshes_cached_headers(checkpoint, device, chunked):
    import torch
    from safetensors.torch import save_file

    files, _ = checkpoint
    loader = SafeTensorsFileLoader(None, device, nogds=True)
    try:
        first = PipelineParallel(None, loader, files, max_batch_bytes=256)
        with closing(first.iterate_weights()) as weights:
            dict(weights)
        replacement = {"replacement": torch.arange(32, dtype=torch.float32)}
        save_file(replacement, files[0])
        second = PipelineParallel(
            None, loader, [files[0]], max_batch_bytes=256 if chunked else None
        )
        with closing(second.iterate_weights()) as weights:
            actual = dict(weights)
        assert set(actual) == set(replacement)
        assert torch.equal(actual["replacement"].cpu(), replacement["replacement"])
    finally:
        loader.close()


def test_standalone_reset_reads_fresh_headers(checkpoint, device):
    import torch
    from safetensors.torch import save_file

    files, _ = checkpoint
    loader = SafeTensorsFileLoader(None, device, nogds=True)
    try:
        loader.add_filenames({0: [files[0]]})
        assert "s0.t0" in loader.get_keys()
        loader.reset()
        save_file({"replacement": torch.ones(4)}, files[0])
        loader.add_filenames({0: [files[0]]})
        assert loader.get_keys() == ["replacement"]
    finally:
        loader.close()


def test_dtype_conversion_invalidates_cached_headers(checkpoint, device, framework):
    import torch

    files, expected = checkpoint
    loader = SafeTensorsFileLoader(None, device, nogds=True)
    try:
        metadata = SafeTensorsMetadata.from_file(files[0], framework)
        loader._set_metadata_cache({files[0]: metadata})
        loader.add_filenames({0: [files[0]]})
        with closing(loader.copy_files_to_device(dtype=DType.F16)) as buffers:
            assert torch.equal(
                buffers.get_tensor("s0.t0").cpu(), expected["s0.t0"].half()
            )
        assert metadata.tensors["s0.t0"].dtype == DType.F16
        assert not loader._metadata_cache
        loader.reset()
        loader.add_filenames({0: [files[0]]})
        with closing(loader.copy_files_to_device()) as buffers:
            tensor = buffers.get_tensor("s0.t0")
            assert tensor.dtype == torch.float32
            assert torch.equal(tensor.cpu(), expected["s0.t0"])
    finally:
        loader.close()


@pytest.fixture(params=["cpu", "cuda:0"])
def view_device(request, framework):
    if framework.get_name() != "pytorch":
        pytest.skip("shared storage is a PyTorch optimization")
    import torch

    if request.param != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return Device.from_str(request.param)


def _make_view_buffer(framework, device, specs, *, start=0, end=None, prefix=0):
    """Build real metadata with deliberately unaligned and mixed-dtype data."""
    import torch

    header = {}
    data = bytearray()
    for name, dtype, tensor, shape in specs:
        offset = len(data)
        data.extend(tensor.reshape(-1).view(torch.uint8).tolist())
        header[name] = {
            "dtype": dtype.value,
            "shape": list(tensor.shape) if shape is None else shape,
            "data_offsets": [offset, len(data)],
        }
    metadata = SafeTensorsMetadata(json.dumps(header), 128, 128 + len(data), framework)
    backing = torch.tensor(
        [0] * prefix + list(data[start:end]), dtype=torch.uint8, device=device.as_str()
    )
    gbuf = fstcpp.gds_device_buffer(
        backing.data_ptr(), backing.numel(), device.type.value == "cuda"
    )
    return metadata, backing, gbuf, 128 + start - prefix


@pytest.mark.parametrize("chunked", [False, True])
def test_shared_views_preserve_offsets_shapes_and_storage(
    framework, view_device, chunked, monkeypatch
):
    import torch

    specs = [
        ("prefix", DType.U8, torch.tensor([7], dtype=torch.uint8), None),
        ("a", DType.F32, torch.tensor([1.25, 2.5]), None),
        ("b", DType.F32, torch.tensor([[3.75, 4.0]]), None),
        ("gap", DType.U8, torch.tensor([8], dtype=torch.uint8), None),
        ("scalar", DType.F32, torch.tensor(5.5), None),
        ("bool", DType.BOOL, torch.tensor([True, False]), None),
        ("empty", DType.F32, torch.empty(0, 3), None),
    ]
    selected = {"a", "b", "scalar"} if chunked else None
    metadata, backing, gbuf, offset = _make_view_buffer(
        framework,
        view_device,
        specs,
        start=1 if chunked else 0,
        end=22 if chunked else None,
        prefix=3,
    )
    views = metadata._get_tensors(gbuf, view_device, offset, names=selected)
    assert list(views) == [s[0] for s in specs if selected is None or s[0] in selected]
    for name, _, expected, _ in specs:
        if name not in views:
            continue
        actual = views[name].get_raw()
        assert torch.equal(actual.cpu(), expected)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        if expected.numel():
            assert actual.data_ptr() == (
                backing.data_ptr()
                + 128
                + metadata.tensors[name].data_offsets[0]
                - offset
            )
    a, b = views["a"].get_raw(), views["b"].get_raw()
    assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    assert (
        views["scalar"].get_raw().untyped_storage().data_ptr()
        != a.untyped_storage().data_ptr()
    )

    # The optional hook's fallback must give the same values and ordering.
    monkeypatch.setattr(framework, "iter_buffer_views", lambda *args, **kwargs: None)
    portable = metadata._get_tensors(gbuf, view_device, offset, names=selected)
    assert list(portable) == list(views)
    for name in views:
        # Copy before comparing: CUDA arithmetic kernels require alignment,
        # while this case deliberately exercises unaligned file offsets.
        assert torch.equal(views[name].get_raw().cpu(), portable[name].get_raw().cpu())
    # The generator and sibling views can disappear while one view remains.
    del views, portable, a
    gc.collect()
    assert torch.equal(b.cpu(), specs[2][2])


@pytest.mark.parametrize(
    "dtype,torch_name,shape",
    [
        (DType.F8_E4M3, "float8_e4m3fn", [2, 4]),
        (DType.F8_E5M2, "float8_e5m2", [2, 4]),
        (DType.F8_E8M0, "float8_e8m0fnu", [2, 4]),
        (DType.F4, "float4_e2m1fn_x2", [2, 8]),
    ],
)
def test_shared_views_preserve_packed_dtype_bytes(
    framework, view_device, dtype, torch_name, shape
):
    import torch

    if not hasattr(torch, torch_name):
        pytest.skip(f"requires torch.{torch_name}")
    raw = torch.arange(8, dtype=torch.uint8).reshape(2, 4)
    expected = raw.view(getattr(torch, torch_name))
    specs = [(name, dtype, expected, shape) for name in ("a", "b")]
    metadata, backing, gbuf, offset = _make_view_buffer(framework, view_device, specs)
    views = metadata._get_tensors(gbuf, view_device, offset)
    for tensor in views.values():
        actual = tensor.get_raw()
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert torch.equal(actual.view(torch.uint8).cpu(), raw)


def test_shared_views_respect_empty_selection_and_buffer_bounds(framework, view_device):
    import torch

    specs = [
        (name, DType.F32, torch.arange(4, dtype=torch.float32), None)
        for name in ("a", "b", "c")
    ]
    metadata, backing, gbuf, offset = _make_view_buffer(
        framework, view_device, specs, start=16, end=32
    )
    assert metadata._get_tensors(gbuf, view_device, offset, names=set()) == {}
    for name in ("a", "c"):
        with pytest.raises(ValueError, match="outside the loader buffer"):
            metadata._get_tensors(gbuf, view_device, offset, names={"b", name})


def test_shared_empty_buffer(framework, view_device):
    import torch

    specs = [(name, DType.F32, torch.empty(0, 3), None) for name in ("a", "b")]
    metadata, backing, gbuf, offset = _make_view_buffer(framework, view_device, specs)
    views = metadata._get_tensors(gbuf, view_device, offset)
    assert set(views) == {"a", "b"}
    assert all(t.get_raw().shape == (0, 3) for t in views.values())


@pytest.mark.parametrize("chunked", [False, True])
def test_shared_views_keep_loader_outputs_independent(
    framework, view_device, tmp_path, chunked
):
    import torch
    from safetensors.torch import save_file

    expected = {f"t{i}": torch.arange(16, dtype=torch.float32) + i for i in range(8)}
    path = str(tmp_path / "views.safetensors")
    save_file(expected, path)
    loader = ParallelLoader(
        None,
        [path],
        device=view_device.as_str(),
        nogds=True,
        max_batch_bytes=128 if chunked else None,
        use_tqdm_on_load=False,
    )
    try:
        actual = dict(loader.iterate_weights())
    finally:
        loader.close()
    gc.collect()
    for name, tensor in actual.items():
        assert torch.equal(tensor.cpu(), expected[name])
    actual["t0"].zero_()
    assert torch.equal(actual["t1"].cpu(), expected["t1"])


def test_explicit_dtype_conversion_keeps_portable_path(
    framework, view_device, monkeypatch
):
    import torch

    specs = [
        (name, DType.F32, torch.arange(4, dtype=torch.float32), None)
        for name in ("a", "b")
    ]
    metadata, backing, gbuf, offset = _make_view_buffer(framework, view_device, specs)

    def unexpected(*args):
        pytest.fail("dtype conversion must not use shared typed storage")

    monkeypatch.setattr(framework, "iter_buffer_views", unexpected)
    result = metadata._get_tensors(gbuf, view_device, offset, dtype=DType.F16)
    for name in ("a", "b"):
        assert torch.equal(result[name].get_raw().cpu(), specs[0][2].half())
        assert metadata.tensors[name].dtype == DType.F16


@pytest.mark.parametrize("target", ["cpu", "cuda:0"])
@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("mode", ["buffered", "mmap", "direct"])
def test_nogds_single_request_splits_and_drains(tmp_path, target, threads, mode):
    import torch

    if target.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    payload = bytes(range(256)) * 4096 + b"ragged"
    path = tmp_path / "data"
    path.write_bytes(payload)
    output = torch.full((len(payload) + 31,), 165, dtype=torch.uint8, device=target)
    buffer = fstcpp.gds_device_buffer(
        output.data_ptr(), output.numel(), target != "cpu"
    )
    if mode == "direct" and not getattr(os, "O_DIRECT", 0):
        pytest.skip("O_DIRECT unavailable")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    if mode == "direct":
        flags |= os.O_DIRECT
    fd = os.open(path, flags)
    before = fstcpp.get_cpp_metrics().bounce_buffer_bytes
    reader = fstcpp.nogds_file_reader(mode == "mmap", 7, threads, target != "cpu", 0)
    try:
        request = reader.submit_read(fd, buffer, 3, len(payload) - 3, 13)
        assert reader.wait_read(request) == output.data_ptr() + 13
        assert output[13 : 13 + len(payload) - 3].cpu().numpy().tobytes() == payload[3:]
        assert torch.all(output[:13] == 165)
        request = reader.submit_read(fd, buffer, 0, 0, 0)
        assert reader.wait_read(request) == output.data_ptr()
        # Destruction must wait even when wait_read has not been called.
        reader.submit_read(fd, buffer, 0, len(payload), 7)
        del reader
        assert output[7 : 7 + len(payload)].cpu().numpy().tobytes() == payload
        assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == before
    finally:
        if "reader" in locals():
            del reader
        os.close(fd)


@pytest.mark.parametrize("target", ["cpu", "cuda:0"])
@pytest.mark.parametrize("mode", ["buffered", "mmap", "direct"])
def test_nogds_truncation_and_next_request(tmp_path, target, mode):
    import torch

    if target.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    path = tmp_path / "short"
    path.write_bytes(b"x" * 8193)
    output = torch.zeros(20001, dtype=torch.uint8, device=target)
    buffer = fstcpp.gds_device_buffer(
        output.data_ptr(), output.numel(), target != "cpu"
    )
    if mode == "direct" and not getattr(os, "O_DIRECT", 0):
        pytest.skip("O_DIRECT unavailable")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    if mode == "direct":
        flags |= os.O_DIRECT
    fd = os.open(path, flags)
    reader = fstcpp.nogds_file_reader(mode == "mmap", 7, 3, target != "cpu", 0)
    try:
        if mode == "mmap":
            with pytest.raises(RuntimeError, match="truncated"):
                reader.submit_read(fd, buffer, 0, output.numel(), 0)
        else:
            request = reader.submit_read(fd, buffer, 0, output.numel(), 0)
            assert reader.wait_read(request) == 0
        request = reader.submit_read(fd, buffer, 0, 8193, 0)
        assert reader.wait_read(request) != 0
        assert output[:8193].cpu().numpy().tobytes() == b"x" * 8193
        with pytest.raises(IndexError):
            reader.submit_read(fd, buffer, 0, 1, output.numel() + 1)
        with pytest.raises(IndexError):
            reader.wait_read(9999)
        with pytest.raises(ValueError):
            reader.submit_read(fd, buffer, 2**63 - 1, 2, 0)
    finally:
        del reader
        os.close(fd)


@pytest.mark.parametrize("target", ["cpu", "cuda:0"])
def test_nogds_multiple_requests_waited_in_reverse_order(tmp_path, target):
    import torch

    if target.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    payload = bytes(range(256)) * 1024
    path = tmp_path / "data"
    path.write_bytes(payload)
    output = torch.full((len(payload),), 165, dtype=torch.uint8, device=target)
    buffer = fstcpp.gds_device_buffer(
        output.data_ptr(), output.numel(), target != "cpu"
    )
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    reader = fstcpp.nogds_file_reader(False, 7, 3, target != "cpu", 0)
    try:
        requests = []
        for offset in range(0, len(payload), 8193):
            length = min(8193, len(payload) - offset)
            requests.append(
                (reader.submit_read(fd, buffer, offset, length, offset), offset)
            )
        for request, offset in reversed(requests):
            assert reader.wait_read(request) == output.data_ptr() + offset
        assert output.cpu().numpy().tobytes() == payload
    finally:
        del reader
        os.close(fd)


def test_nogds_lane_schedule_takes_devices_in_turn():
    block = 4096
    # Reads 0 and 2 share device 1, read 3 ends in a one-byte block, and
    # read 4 is empty and takes no block.
    reads = [(1, 4 * block), (2, block), (1, 2 * block), (3, block + 1), (2, 0)]
    assert fstcpp._lane_schedule(reads, block) == [
        (0, 0),
        (1, 0),
        (3, 0),
        (0, block),
        (3, block),
        (0, 2 * block),
        (0, 3 * block),
        (2, 0),
        (2, block),
    ]


def test_nogds_lane_schedule_keeps_one_device_in_order():
    block = 4096
    reads = [(7, 3 * block), (7, block), (7, 2 * block)]
    assert fstcpp._lane_schedule(reads, block) == [
        (0, 0),
        (0, block),
        (0, 2 * block),
        (1, 0),
        (2, 0),
        (2, block),
    ]


def test_nogds_reads_files_on_one_device_in_order(tmp_path):
    """Queue a large file, then a small one in the same directory, on one
    worker with 4 KiB blocks. The small file shares the large one's lane, so
    the large file is fully read before the small one completes."""
    import torch

    # The large file takes 8192 blocks.
    large = bytes(range(256)) * (32 * 4096)
    small = b"s" * 4096
    (tmp_path / "large").write_bytes(large)
    (tmp_path / "small").write_bytes(small)
    out_large = torch.full((len(large),), 165, dtype=torch.uint8)
    out_small = torch.full((len(small),), 165, dtype=torch.uint8)
    buf_large = fstcpp.gds_device_buffer(out_large.data_ptr(), len(large), False)
    buf_small = fstcpp.gds_device_buffer(out_small.data_ptr(), len(small), False)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    fd_large = os.open(tmp_path / "large", flags)
    fd_small = os.open(tmp_path / "small", flags)
    reader = fstcpp.nogds_file_reader(False, 8, 1, False, 0)
    try:
        req_large = reader.submit_read(fd_large, buf_large, 0, len(large), 0)
        req_small = reader.submit_read(fd_small, buf_small, 0, len(small), 0)
        assert reader.wait_read(req_small) == out_small.data_ptr()
        assert out_large.numpy().tobytes() == large
        assert reader.wait_read(req_large) == out_large.data_ptr()
        assert out_small.numpy().tobytes() == small
    finally:
        del reader
        os.close(fd_large)
        os.close(fd_small)


@pytest.fixture
def second_file_system(tmp_path):
    """A directory on a file system other than tmp_path's."""
    other = Path("/dev/shm")
    if not other.is_dir() or other.stat().st_dev == tmp_path.stat().st_dev:
        pytest.skip("needs a second file system at /dev/shm")
    path = Path(tempfile.mkdtemp(dir=other))
    yield path
    shutil.rmtree(path)


@pytest.mark.parametrize("target", ["cpu", "cuda:0"])
@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("file_systems", [1, 2])
def test_nogds_interleaved_files_and_requests(
    tmp_path, request, target, threads, file_systems
):
    import torch

    if target.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    # With two file systems the middle file is on the second one, so the
    # workers take blocks from two lanes.
    dirs = [tmp_path] * 3
    if file_systems == 2:
        dirs[1] = request.getfixturevalue("second_file_system")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    payloads, fds = [], []
    for i, directory in enumerate(dirs):
        payload = bytes((b + i) % 256 for b in range(256)) * (64 + 37 * i)
        (directory / f"f{i}").write_bytes(payload)
        payloads.append(payload)
        fds.append(os.open(directory / f"f{i}", flags))
    total = sum(len(p) for p in payloads)
    output = torch.full((total,), 165, dtype=torch.uint8, device=target)
    buffer = fstcpp.gds_device_buffer(output.data_ptr(), total, target != "cpu")
    reader = fstcpp.nogds_file_reader(False, 7, threads, target != "cpu", 0)
    try:
        # Each file is read as several requests, submitted file by file.
        requests, base = [], 0
        for fd, payload in zip(fds, payloads):
            for offset in range(0, len(payload), 5000):
                length = min(5000, len(payload) - offset)
                req = reader.submit_read(fd, buffer, offset, length, base + offset)
                requests.append((req, base + offset))
            base += len(payload)
        for req, at in reversed(requests):
            assert reader.wait_read(req) == output.data_ptr() + at
        assert output.cpu().numpy().tobytes() == b"".join(payloads)
    finally:
        del reader
        for fd in fds:
            os.close(fd)


@pytest.mark.parametrize("size,threads", [(0, 1), (1, 0), (1024, 1025)])
def test_nogds_invalid_configuration_does_not_leak_buffers(size, threads):
    before = fstcpp.get_cpp_metrics().bounce_buffer_bytes
    with pytest.raises(ValueError):
        fstcpp.nogds_file_reader(False, size, threads, False, 0)
    assert fstcpp.get_cpp_metrics().bounce_buffer_bytes == before


def test_nogds_copier_reports_native_read_failure(tmp_path):
    import torch
    from safetensors.torch import save_file

    path = tmp_path / "truncated.safetensors"
    save_file({"weight": torch.arange(4096)}, str(path))
    with closing(SafeTensorsFileLoader(None, "cpu", nogds=True)) as loader:
        meta = SafeTensorsMetadata.from_file(str(path), loader.framework)
        os.truncate(path, meta.header_length + 1)
        copier = loader.copier_constructor(meta, loader.device, loader.framework)
        buffer = copier.submit_io(False, 16 * 2**20)
        try:
            with pytest.raises(Exception, match="wait_nogds_read failed"):
                copier.wait_io(buffer)
        finally:
            loader.framework.free_tensor_memory(buffer, loader.device)


def test_nogds_reused_device_buffer_waits_for_pending_clone(tmp_path):
    """A clone queued before free must finish before native streams overwrite it."""
    import torch
    from safetensors.torch import save_file

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    if torch.version.hip is not None or not hasattr(torch.cuda, "_sleep"):
        pytest.skip("CUDA delayed-work helper required")
    expected = torch.full((6 * 2**20,), 54, dtype=torch.uint8)
    replacement = torch.full_like(expected, 154)
    old_path, new_path = tmp_path / "old.safetensors", tmp_path / "new.safetensors"
    save_file({"weight": expected}, str(old_path))
    save_file({"weight": replacement}, str(new_path))
    with closing(
        SafeTensorsFileLoader(None, "cuda:0", nogds=True, max_threads=3)
    ) as loader:

        def make_copier(path):
            meta = SafeTensorsMetadata.from_file(str(path), loader.framework)
            return loader.copier_constructor(meta, loader.device, loader.framework)

        first = make_copier(old_path)
        first_buffer = first.submit_io(False, 16 * 2**30)
        tensors = first.wait_io(first_buffer)
        first_pointer = first_buffer.get_base_address()
        torch.cuda._sleep(100_000_000)
        retained = tensors["weight"].get_raw().clone()
        loader.framework.free_tensor_memory(first_buffer, loader.device)
        del tensors
        second = make_copier(new_path)
        second_buffer = second.submit_io(False, 16 * 2**30)
        try:
            assert second_buffer.get_base_address() == first_pointer
            second.wait_io(second_buffer)
            assert torch.equal(retained.cpu(), expected)
        finally:
            loader.framework.free_tensor_memory(second_buffer, loader.device)


@pytest.mark.parametrize("set_numa", [True, False])
def test_nogds_reader_numa_opt_out(monkeypatch, set_numa, input_files):
    """The existing loader switch controls per-reader NUMA placement."""
    import torch

    import fastsafetensors.copier.nogds as nogds_module

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    calls = []
    native = fstcpp.nogds_file_reader

    def reader(*args):
        calls.append(args)
        return native(*args)

    monkeypatch.setattr(fstcpp, "nogds_file_reader", reader)
    monkeypatch.setattr(nogds_module, "get_device_numa_node", lambda device: 0)
    loader = SafeTensorsFileLoader(
        pg=None,
        device="cuda:0",
        nogds=True,
        set_numa=set_numa,
        bbuf_size_kb=1024,
        max_threads=2,
    )
    try:
        # The reader is built for the first file the loader reads.
        loader.add_filenames({0: [input_files[0]]})
        loader.copy_files_to_device().close()
        assert calls[-1][5] == (0 if set_numa else -1)
    finally:
        loader.close()


@pytest.mark.parametrize("placement", [True, False])
def test_nogds_numa_worker_affinity_and_caller_policy(placement):
    """Reader placement must not change the caller's affinity or memory policy."""
    import ctypes
    import pathlib
    import sys
    import time

    import torch

    if not sys.platform.startswith("linux") or not torch.cuda.is_available():
        pytest.skip("Linux CUDA NUMA test")
    node = get_device_numa_node(0)
    if node is None or node < 0:
        pytest.skip("GPU NUMA topology unavailable")
    try:
        lib = ctypes.CDLL("libnuma.so.1", use_errno=True)
    except OSError:
        pytest.skip("libnuma unavailable")

    def memory_policy():
        mode = ctypes.c_int()
        mask = (ctypes.c_ulong * 16)()
        if lib.get_mempolicy(ctypes.byref(mode), mask, 1024, None, 0) != 0:
            pytest.skip("get_mempolicy is unavailable in this environment")
        return mode.value, list(mask)

    node_cpus = set()
    text = pathlib.Path(f"/sys/devices/system/node/node{node}/cpulist").read_text()
    for item in text.strip().split(","):
        bounds = item.split("-")
        node_cpus.update(range(int(bounds[0]), int(bounds[-1]) + 1))
    original_affinity = os.sched_getaffinity(0)
    available = node_cpus & original_affinity
    if len(available) < 2:
        pytest.skip("Need at least two allowed CPUs in the GPU NUMA node")
    # Initialize CUDA allocation internals before counting reader threads.
    warmup = fstcpp.nogds_file_reader(False, 1024, 2, True, 0, node)
    del warmup
    reader = None
    try:
        os.sched_setaffinity(0, {min(available)})
        caller_affinity = os.sched_getaffinity(0)
        caller_policy = memory_policy()
        existing = set(os.listdir("/proc/self/task"))
        reader = fstcpp.nogds_file_reader(
            False, 1024, 2, True, 0, node if placement else -1
        )
        deadline = time.monotonic() + 2
        while True:
            # Linux can briefly retain an exited allocator task after join().
            threads = set(os.listdir("/proc/self/task")) - existing
            affinities = []
            for thread in threads:
                try:
                    affinities.append(os.sched_getaffinity(int(thread)))
                except ProcessLookupError:
                    pass
            placed = (
                all(len(a) > 1 and a <= node_cpus for a in affinities)
                if placement
                else all(a == caller_affinity for a in affinities)
            )
            if len(affinities) == 2 and placed:
                break
            if time.monotonic() >= deadline:
                pytest.fail(f"Workers not placed on GPU NUMA node: {affinities}")
            time.sleep(0.01)
        if not placement:
            assert all(a == caller_affinity for a in affinities)
        assert os.sched_getaffinity(0) == caller_affinity
        assert memory_policy() == caller_policy
    finally:
        del reader
        os.sched_setaffinity(0, original_affinity)


def test_nogds_first_loader_resolves_numa_after_runtime_init(input_files):
    """A fresh process must resolve topology before constructing its first reader."""
    import subprocess
    import sys
    import textwrap

    import torch

    if not sys.platform.startswith("linux") or not torch.cuda.is_available():
        pytest.skip("Linux CUDA NUMA test")
    if get_device_numa_node(0) is None:
        pytest.skip("GPU NUMA topology unavailable")
    code = textwrap.dedent(
        """
        from fastsafetensors import SafeTensorsFileLoader, cpp
        from fastsafetensors.common import get_device_numa_node
        assert cpp.get_device_pci_bus(0) == ''
        native = cpp.nogds_file_reader
        calls = []
        def reader(*args):
            calls.append(args)
            return native(*args)
        cpp.nogds_file_reader = reader
        loader = SafeTensorsFileLoader(None, 'cuda:0', nogds=True,
                                      bbuf_size_kb=1024, max_threads=2)
        try:
            # The reader is built for the first file the loader reads.
            loader.add_filenames({0: [CHECKPOINT]})
            loader.copy_files_to_device().close()
            node = get_device_numa_node(0)
            assert node is not None
            assert calls[-1][5] == node, (calls, node)
        finally:
            loader.close()
        """
    ).replace("CHECKPOINT", repr(input_files[0]))
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture
def gds_pool_input(tmp_path):
    import hashlib

    from fastsafetensors.common import resolve_runtime_lib_name

    pytest.importorskip("torch")
    fstcpp.load_library_functions(resolve_runtime_lib_name())
    path = tmp_path / "pool.bin"
    data = hashlib.shake_256(b"cuFile pool test").digest(16 * 1024 * 1024)
    data += b"partial-tail"
    path.write_bytes(data)
    return path, data


@pytest.mark.parametrize("gpu", [None, 0, 4])
@pytest.mark.parametrize("registered", [False, True])
def test_gds_pool_split_requests_and_offset(gds_pool_input, gpu, registered):
    import torch

    path, data = gds_pool_input
    use_cuda = gpu is not None
    if use_cuda and (not torch.cuda.is_available() or torch.cuda.device_count() <= gpu):
        pytest.skip("GPU unavailable")
    if use_cuda and not os.path.exists("/dev/nvidia-fs0"):
        pytest.skip("GDS device unavailable")
    if use_cuda:
        assert fstcpp.init_gds() == 0
    device = "cpu" if gpu is None else f"cuda:{gpu}"
    torch.cuda.set_device(gpu or 0) if use_cuda else None
    tensor = torch.full((len(data) + 4096,), 211, dtype=torch.uint8, device=device)
    if use_cuda:
        torch.cuda.synchronize(gpu)
    buf = fstcpp.gds_device_buffer(tensor.data_ptr(), tensor.numel(), use_cuda)
    fh = fstcpp.gds_file_handle(str(path), False, use_cuda)
    if registered:
        assert buf.cufile_register(0, tensor.numel()) == 0
    reader = fstcpp.gds_file_reader(4, use_cuda, gpu or 0, 1024 * 1024, -1)
    # Two requests with distinct destination and file offsets. Registered
    # requests retain their base; the first request deliberately covers EOF pad.
    first = reader.submit_read(fh, buf, 4096, len(data), 0, len(data))
    assert reader.wait_read(first) == len(data) - 4096
    second = reader.submit_read(fh, buf, 0, 4096, len(data), len(data))
    assert reader.wait_read(second) == 4096
    if use_cuda:
        torch.cuda.synchronize(gpu)
    assert tensor[: len(data) - 4096].cpu().numpy().tobytes() == data[4096:]
    assert tensor[len(data) :].cpu().numpy().tobytes() == data[:4096]
    if registered:
        buf.cufile_deregister(0)
    del reader, fh, buf


def test_gds_pool_drains_on_destruction(gds_pool_input):
    import torch

    path, data = gds_pool_input
    tensor = torch.empty(len(data), dtype=torch.uint8)
    buf = fstcpp.gds_device_buffer(tensor.data_ptr(), tensor.numel(), False)
    reader = fstcpp.gds_file_reader(4, False, 0, 4096, -1)
    fh = fstcpp.gds_file_handle(str(path), False, False)
    reader.submit_read(fh, buf, 0, len(data), 0, len(data))
    del fh
    del reader
    gc.collect()
    assert tensor.numpy().tobytes() == data


def test_gds_pool_truncated_input_fails(gds_pool_input):
    import torch

    path, data = gds_pool_input
    tensor = torch.empty(len(data), dtype=torch.uint8)
    buf = fstcpp.gds_device_buffer(tensor.data_ptr(), tensor.numel(), False)
    fh = fstcpp.gds_file_handle(str(path), False, False)
    os.truncate(path, 4096)
    reader = fstcpp.gds_file_reader(4, False, 0, 4096, -1)
    req = reader.submit_read(fh, buf, 0, len(data), 0, len(data))
    assert reader.wait_read(req) == -1


@pytest.mark.parametrize("threads,block", [(0, 4096), (-1, 4096), (2, 0), (1025, 4096)])
def test_gds_pool_invalid_configuration(threads, block):
    with pytest.raises(ValueError):
        fstcpp.gds_file_reader(threads, False, 0, block)


@pytest.mark.parametrize(
    "ptr_off,length", [(17, 0), (16, 1), (2**64 - 1, 16), (1, 2**64 - 1)]
)
def test_gds_pool_invalid_destination(gds_pool_input, ptr_off, length):
    import torch

    path, data = gds_pool_input
    tensor = torch.empty(16, dtype=torch.uint8)
    buf = fstcpp.gds_device_buffer(tensor.data_ptr(), tensor.numel(), False)
    fh = fstcpp.gds_file_handle(str(path), False, False)
    reader = fstcpp.gds_file_reader(2, False, 0)
    with pytest.raises(IndexError, match="destination out of bounds"):
        reader.submit_read(fh, buf, 0, length, ptr_off, len(data))
