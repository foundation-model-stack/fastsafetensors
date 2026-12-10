# SPDX-License-Identifier: Apache-2.0
"""Load beta checkpoints through a single reusable pinned host buffer."""

from threading import Lock
from typing import Optional

from ...copier.base import CopierInterface, DummyDeviceBuffer, validated_byte_ranges
from ...copier.registry import register_copier_constructor
from ...st_types import DeviceType, DType
from ..metadata_ext.spyre import SpyreBetaSafeTensorsMetadata

_transfer_lock = Lock()
# If completion is unknown, keep the DMA resources alive and refuse more work.
_failed_transfer = None


def _read_into(stream, view, offset):
    stream.seek(offset)
    done = 0
    while done < len(view):
        with view[done:] as tail:
            count = stream.readinto(tail)
        if not count:
            raise OSError(f"unexpected end of file at {offset + done}")
        done += count


class SpyreCopier(CopierInterface):
    device_native = True
    # A gap may contain a filtered-out tensor; do not turn it into a read.
    tensor_filter_merge_gap = 0

    def __init__(self, metadata, device, framework, capacity):
        self.metadata = metadata
        self.device = device
        self.framework = framework
        self.capacity = capacity
        self.block_size = 0
        self.specs = getattr(metadata, "metadata_ext", None)
        if not isinstance(self.specs, SpyreBetaSafeTensorsMetadata):
            raise ValueError(f"{metadata.src}: expected a Spyre beta checkpoint")
        self.names = metadata.tensors.keys()

    def set_byte_ranges(self, byte_ranges: Optional[list[tuple[int, int]]]) -> None:
        ranges = validated_byte_ranges(self.metadata, byte_ranges)
        if ranges is None:
            self.names = self.metadata.tensors.keys()
            return

        merged: list[tuple[int, int]] = []
        for lo, hi in ranges:
            if merged and lo == merged[-1][1]:
                merged[-1] = (merged[-1][0], hi)
            else:
                merged.append((lo, hi))

        names = []
        run = 0
        header = self.metadata.header_length
        # Metadata frames and validated ranges are both ordered by file offset.
        for name, frame in self.metadata.tensors.items():
            start, end = frame.data_offsets
            while run < len(merged) and merged[run][1] <= header + start:
                run += 1
            if run == len(merged):
                break
            lo, hi = merged[run]
            if lo <= header + start and header + end <= hi:
                names.append(name)
        self.names = names

    def set_chunk(self, byte_ranges, names, allocation_size=None):
        if allocation_size is not None:
            raise ValueError("Spyre does not support padded chunk allocations")
        ranges = validated_byte_ranges(self.metadata, byte_ranges)
        if ranges is None or not names <= self.metadata.tensors.keys():
            raise ValueError("invalid Spyre chunk selection")
        for name in names:
            start, end = self.metadata.tensors[name].data_offsets
            start += self.metadata.header_length
            end += self.metadata.header_length
            for lo, hi in ranges:
                if lo <= start < hi:
                    start = hi
                if start >= end:
                    break
            if start < end:
                raise ValueError(f"{name}: Spyre chunks must cover whole tensors")
        self.names = [name for name in self.metadata.tensors if name in names]

    def submit_io(self, use_buf_register, max_copy_block_size):
        self.block_size = min(self.capacity, max_copy_block_size) // 128 * 128
        if self.block_size == 0:
            raise ValueError("Spyre copy block must fit one 128-byte stick")
        return DummyDeviceBuffer()

    def wait_io(self, gbuf, dtype=DType.AUTO, noalign=False, owner=None):
        global _failed_transfer
        block_size, self.block_size = self.block_size, 0
        if dtype != DType.AUTO:
            raise ValueError("Spyre loading does not support dtype conversion")
        if not block_size or not self.names:
            return {}

        import torch
        from torch_spyre._C import (
            SpyreStreamError,
            SpyreTensorLayout,
            copy_buffer_ranges,
            get_composite_address,
            spyre_empty_with_layout,
            stream_get_error,
        )

        from ...frameworks._torch import dtype_convert

        target = torch.device(self.device.as_str())
        out = {}
        with _transfer_lock, open(self.metadata.src, "rb", buffering=0) as stream:
            if _failed_transfer is not None:
                raise RuntimeError("Spyre DMA completion unknown; restart the process")
            dma_stream = torch.spyre.current_stream(target)
            slot = torch.empty(
                block_size, dtype=torch.uint8, device="cpu", pin_memory=True
            )
            with memoryview(slot.numpy()) as host:
                for name in self.names:
                    spec = self.specs.tensor_exts[name]
                    shape = spec.logical_shape
                    stride = [1] * len(shape)
                    for axis in range(len(shape) - 2, -1, -1):
                        stride[axis] = stride[axis + 1] * shape[axis + 1]
                    torch_dtype = dtype_convert[spec.logical_dtype]
                    raw = spyre_empty_with_layout(
                        shape,
                        stride,
                        torch_dtype,
                        SpyreTensorLayout(shape, torch_dtype),
                        device=target,
                    )
                    handle = get_composite_address(raw)
                    if (
                        handle.num_chunks != 1
                        or handle.total_size != spec.physical_nbytes
                    ):
                        raise ValueError(
                            f"{name}: Spyre allocation differs from payload size"
                        )
                    start = (
                        self.metadata.header_length
                        + self.metadata.tensors[name].data_offsets[0]
                    )
                    for offset in range(0, spec.physical_nbytes, block_size):
                        length = min(block_size, spec.physical_nbytes - offset)
                        with host[:length] as part:
                            _read_into(stream, part, start + offset)
                            try:
                                copy_buffer_ranges(
                                    [(part, handle, offset, length)], stream=dma_stream
                                )
                            finally:
                                try:
                                    if (
                                        stream_get_error(dma_stream._cdata)
                                        != SpyreStreamError.Success
                                    ):
                                        raise RuntimeError(
                                            "Spyre stream failed before synchronization"
                                        )
                                    dma_stream.synchronize()
                                    if (
                                        stream_get_error(dma_stream._cdata)
                                        != SpyreStreamError.Success
                                    ):
                                        raise RuntimeError(
                                            "Spyre stream failed after synchronization"
                                        )
                                except BaseException as error:
                                    _failed_transfer = (slot, raw, handle, dma_stream)
                                    raise RuntimeError(
                                        "Spyre DMA completion unknown; restart the process"
                                    ) from error
                    out[name] = self.framework.wrap_tensor(raw)
        return out


def _load_library(device, framework, **kwargs):
    if device.type != DeviceType.SPYRE or framework.get_name() != "pytorch":
        raise ValueError("Spyre loading requires a Spyre device and PyTorch")
    import torch
    import torch_spyre
    from torch_spyre._C import copy_buffer_ranges

    if torch._C._get_privateuse1_backend_name() != "spyre":
        torch_spyre._autoload()
    if not callable(copy_buffer_ranges):
        raise RuntimeError("torch-spyre must provide copy_buffer_ranges")


@register_copier_constructor(
    "spyre", SpyreCopier, load_library=_load_library, staging=True
)
def new_spyre_copier(device, bbuf_size_kb=None, **kwargs):
    capacity = (16 * 1024 if bbuf_size_kb is None else bbuf_size_kb) * 1024
    if not isinstance(capacity, int) or capacity <= 0:
        raise ValueError("Spyre bounce buffer size must be a positive integer")

    def construct(metadata, device, framework):
        return SpyreCopier(metadata, device, framework, capacity)

    return construct
