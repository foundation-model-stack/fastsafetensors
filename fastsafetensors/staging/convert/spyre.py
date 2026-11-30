# SPDX-License-Identifier: Apache-2.0
"""Bounded conversion of dense safetensors to the Spyre beta profile."""

import os
from collections.abc import Sequence
from math import prod

from ...common import SafeTensorsMetadata
from ...frameworks import get_framework_op
from ...saver import WriteEntry, plan_shards, shard_paths, write_shards
from ...st_types import DTYPE_SIZES, Device, DType
from ..metadata_ext.spyre import (
    SafeTensorsMetadataSpyreBeta,
    SpyreMetadataExtBeta,
    SpyreTensorMetadataBeta,
)


def _conversion_tiles(shape, stick, source_width, workspace_bytes):
    """Yield compact shape, source runs, output offset and length."""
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
    num_shards: int = 16,
    fsync: bool = False,
    progress=None,
    workspace_bytes: int = 8 << 20,
) -> list[str]:
    """Convert explicit safetensors file paths to Spyre beta shards.

    The caller resolves directories and indexes. No device tensors are allocated.
    Each CPU input tile, its cast, and its output slice is individually bounded
    by ``workspace_bytes``. The bound does not include the file mappings or
    page cache. Dense floating-point conversion and I32-to-I32 conversion are
    supported; no model or TP transforms are performed. Use an unused output base.
    """
    if isinstance(source_paths, (str, bytes)) or not source_paths:
        raise ValueError("source_paths must be a nonempty sequence of file paths")
    dtype = DType(dtype)
    if not SpyreTensorMetadataBeta.is_supported_dtype(dtype):
        raise ValueError(
            f"conversion dtype must be one of {list(SpyreTensorMetadataBeta._FORMATS.keys())}"
        )
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if type(workspace_bytes) is not int or workspace_bytes < 512:
        raise ValueError("conversion workspace must be an integer >= 512 bytes")

    paths = shard_paths(base, num_shards)
    if any(os.path.lexists(path) for path in paths):
        raise FileExistsError("conversion output already exists; choose a new base")

    framework = get_framework_op("pytorch")
    _, stick = SpyreTensorMetadataBeta._FORMATS[dtype]
    entries = []
    for path in source_paths:
        meta = SafeTensorsMetadata.from_file(path, framework)
        converted = SafeTensorsMetadataSpyreBeta.from_original(meta, dtype)
        for name, spec in converted.tensors.items():
            entries.append(
                WriteEntry(
                    name,
                    DType.U8,
                    [spec.nbytes],
                    spec.nbytes,
                    (path, meta.header_length, meta.tensors[name], spec),
                )
            )

    def shard_metadata(shard: Sequence[WriteEntry]) -> dict[str, str]:
        return SpyreMetadataExtBeta.metadata({e.name: e.source[3] for e in shard})

    plans = plan_shards(entries, paths, shard_metadata=shard_metadata)
    from torch import uint8
    from torch_spyre import _C

    encode = getattr(_C, "convert_buffers", None)
    if not callable(encode):
        raise RuntimeError("Spyre conversion requires torch_spyre._C.convert_buffers")

    def fill(work):
        for buffer, entry in work:
            path, header, frame, _ = entry.source
            source_width = int(DTYPE_SIZES[frame.dtype])
            data_start = header + frame.data_offsets[0]
            with open(path, "rb", buffering=0) as stream:
                for shape, runs, offset, length in _conversion_tiles(
                    frame.shape, stick, source_width, workspace_bytes
                ):
                    src = framework.get_empty_tensor(shape, frame.dtype, Device())
                    with memoryview(
                        src.get_raw().reshape(-1).view(uint8).numpy()
                    ) as view:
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
                        memoryview(
                            cast.get_raw().reshape(-1).view(uint8).numpy()
                        ) as source_view,
                        buffer[offset : offset + length] as output,
                    ):
                        encode([(output, source_view, shape, dtype.value)])
                    del cast, src
            if progress is not None:
                progress(entry.name, entry.nbytes)

    return write_shards(plans, fill, fsync=fsync)
