# SPDX-License-Identifier: Apache-2.0
"""Bounded conversion of dense safetensors to the Spyre beta profile."""

import os
from collections.abc import Sequence
from math import prod

from ...common import SafeTensorsMetadata, init_logger
from ...frameworks import get_framework_op
from ...saver import WriteEntry, plan_shards, shard_paths, write_shards
from ...st_types import Device, DType
from ..metadata_ext.spyre import SpyreBetaSafeTensorsMetadata, SpyreBetaTensorExt

logger = init_logger(__name__)


def _conversion_tiles(shape, dtype, source_width, workspace_bytes):
    """Yield compact shape, source runs, output offset and length."""
    width = 2 if dtype in {DType.F16, DType.BF16} else 4
    stick = 128 // width
    # A complete padded stick is the smallest independent conversion unit.
    row_budget = workspace_bytes // max(128, stick * source_width)
    if not shape:
        yield [], [(0, 1)], 0, 128
        return
    if len(shape) == 1:
        columns_per_tile = row_budget * stick
        for col in range(0, shape[0], columns_per_tile):
            count = min(columns_per_tile, shape[0] - col)
            yield [count], [(col, count)], col // stick * 128, (
                (count + stick - 1) // stick * 128
            )
        return
    rows, columns = shape[0], shape[-1]
    middle_count = prod(shape[1:-1])
    blocks = (columns + stick - 1) // stick
    rows_per_tile = min(rows, row_budget)
    blocks_per_tile = max(1, row_budget // rows) if rows_per_tile == rows else 1
    for middle in range(middle_count):
        for block in range(0, blocks, blocks_per_tile):
            tile_blocks = min(blocks_per_tile, blocks - block)
            col = block * stick
            count = min(tile_blocks * stick, columns - col)
            for row in range(0, rows, rows_per_tile):
                tile_rows = min(rows_per_tile, rows - row)
                runs = [
                    ((r * middle_count + middle) * columns + col, count)
                    for r in range(row, row + tile_rows)
                ]
                offset = ((middle * blocks + block) * rows + row) * 128
                yield [tile_rows, count], runs, offset, tile_rows * tile_blocks * 128


def _read_into(stream, buffer: memoryview, offset: int) -> None:
    stream.seek(offset)
    done = 0
    while done < len(buffer):
        with buffer[done:] as remaining:
            count = stream.readinto(remaining)
        if not count:
            raise OSError(f"unexpected end of file at {offset + done}")
        done += count


def convert_to_spyre(
    source_paths: Sequence[str],
    base: str,
    *,
    dtype: DType = DType.F16,
    fsync: bool = False,
    progress=None,
    workspace_bytes: int = 8 << 20,
) -> list[str]:
    """Convert plain safetensors file paths to extended Spyre device format.

    Input buffers, casts and padded output slices are each bounded by
    workspace_bytes. Tensors that fit are read and converted in one go.
    """
    if dtype not in {DType.F16, DType.BF16}:
        raise ValueError("conversion dtype must be F16 or BF16")
    if type(workspace_bytes) is not int or workspace_bytes < 512:
        raise ValueError("conversion workspace must be an integer >= 512 bytes")

    paths = shard_paths(base, 1)
    if any(os.path.lexists(path) for path in paths):
        raise FileExistsError("conversion output already exists; choose a new base")

    framework = get_framework_op("pytorch")
    from torch_spyre import _C

    convert_buffers = getattr(_C, "convert_buffers", None)
    if not callable(convert_buffers):
        raise RuntimeError("Spyre conversion requires torch_spyre._C.convert_buffers")

    def host_buffer_view(tensor):
        return memoryview(tensor.view(-1).view(DType.U8).get_raw().numpy())

    entries = []
    for path in source_paths:
        meta = SafeTensorsMetadata.from_file(path, framework)
        if getattr(meta, "metadata_ext", None) is not None:
            logger.warning(f"Skip {path}: already has extended metadata")
            continue
        for name, frame in meta.tensors.items():
            if frame.dtype not in {DType.F16, DType.BF16, DType.F32, DType.F64}:
                raise ValueError(f"{name}: conversion requires floating-point weights")
            ext = SpyreBetaTensorExt.from_plain(frame, dtype)
            entries.append(
                WriteEntry(
                    name,
                    DType.U8,
                    [ext.physical_nbytes],
                    ext.physical_nbytes,
                    (path, meta.header_length, frame, ext),
                )
            )

    if len(entries) == 0:
        return []

    def shard_metadata(entries: Sequence[WriteEntry]) -> dict[str, str]:
        return SpyreBetaSafeTensorsMetadata.to_ext(
            {e.name: e.source[3].to_ext_desc() for e in entries}
        )

    plans = plan_shards(entries, paths, shard_metadata=shard_metadata)

    def fill(work):
        for buffer, e in work:
            path, header, frame, _ = e.source
            source_width = int(framework.get_dtype_size(frame.dtype))
            data_start = header + frame.data_offsets[0]
            numel = prod(frame.shape)
            # The cast is no larger than the padded output.
            if max(numel * source_width, e.nbytes) <= workspace_bytes:
                tiles = ((frame.shape, [(0, numel)], 0, e.nbytes),)
            else:
                tiles = _conversion_tiles(
                    frame.shape, dtype, source_width, workspace_bytes
                )
            with open(path, "rb", buffering=0) as stream:
                for shape, runs, offset, length in tiles:
                    src = framework.get_empty_tensor(shape, frame.dtype, Device())
                    with host_buffer_view(src) as view:
                        cursor = 0
                        for start, count in runs:
                            end = cursor + count * source_width
                            with view[cursor:end] as part:
                                _read_into(
                                    stream, part, data_start + start * source_width
                                )
                            cursor = end
                    cast = src.to(dtype=dtype)
                    with (
                        host_buffer_view(cast) as source_view,
                        buffer[offset : offset + length] as output,
                    ):
                        convert_buffers([(output, source_view, shape, dtype.value)])
                    del cast, src
            if progress is not None:
                progress(e.name, e.nbytes)

    return write_shards(plans, fill, fsync=fsync)
