# SPDX-License-Identifier: Apache-2.0
"""Save and read caller-prepared CPU state and default-layout Spyre weights.

With staging enabled, save the finalized tensors for one rank::

    files = SpyreCheckpointWriter().save(
        output_prefix, cpu_tensors=host_state, native_tensors=local_weights
    )

Pass the two ordered file sets to the reader on a later load. For example,
restore CPU state before installing device weights::

    reader = SpyreCheckpointReader(files, device="spyre:0")
    with closing(reader.iter_cpu()) as tensors:
        restore_host(tensors)
    with closing(reader.iter_native()) as tensors:
        install_weights(tensors)

The caller selects the rank's files, initializes the device, and handles
tensor attachment and aliases. No model or placement recipe is persisted.
"""

import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from ..common import SafeTensorsMetadata, staging_enabled
from ..frameworks import get_framework_op
from ..parallel_loader import ParallelLoader
from ..saver import (
    WriteEntry,
    plain_entry,
    plan_shards,
    shard_paths,
    tensor_fill,
    validate_shard_set,
    write_shards,
)
from ..st_types import Device, DeviceType, DType
from .convert.spyre import (
    _encode_tile,
    _get_encoder,
    _tiles_for_tensor,
    _validate_workspace,
)
from .metadata_ext import DEVICE_NATIVE_FORMAT_KEY
from .metadata_ext.spyre import SpyreBetaSafeTensorsMetadata, SpyreBetaTensorExt

if TYPE_CHECKING:
    from torch import Tensor


def _require_staging() -> None:
    if not staging_enabled():
        raise ValueError("Spyre checkpoints require FASTSAFETENSORS_ENABLE_STAGING=1")


def _pack_tile(flat, shape, runs):
    if len(runs) == 1:
        start, count = runs[0]
        return flat.narrow(0, start, count).view(shape)
    tile = flat.new_empty(shape)
    packed = tile.view(-1)
    cursor = 0
    for start, count in runs:
        packed.narrow(0, cursor, count).copy_(flat.narrow(0, start, count))
        cursor += count
    return tile


@dataclass(frozen=True)
class SpyreCheckpointFiles:
    """Two ordered shard sets; either may be empty."""

    cpu: tuple[str, ...] = ()
    native: tuple[str, ...] = ()


class SpyreCheckpointWriter:
    """Write rank-local tensors prepared by the caller; no model traversal or TP.

    Native sources must be contiguous F16/BF16 CPU tensors intended for the
    default Spyre layout. Custom layouts and strided native tensors are not
    supported. CPU state retains its dtype and is stored as ordinary safetensors.
    """

    def __init__(self, *, workspace_bytes: int = 8 << 20, fsync: bool = False):
        _validate_workspace(workspace_bytes)
        self.workspace_bytes = workspace_bytes
        self.fsync = fsync

    def save(
        self,
        base: str,
        *,
        cpu_tensors: Mapping[str, "Tensor"],
        native_tensors: Mapping[str, "Tensor"],
        num_shards: int = 1,
    ) -> SpyreCheckpointFiles:
        """Write new files at ``<base>-cpu-*`` and ``<base>-native-*``.

        ``num_shards`` is the maximum shard count for each set. Publish the
        returned file list only on success; publication of individual shard
        files is not an atomic transaction across the two sets.
        """
        _require_staging()
        if type(num_shards) is not int or num_shards < 1:
            raise ValueError("num_shards must be a positive integer")
        if not cpu_tensors and not native_tensors:
            raise ValueError("no tensors to save")
        if cpu_tensors.keys() & native_tensors.keys():
            raise ValueError("duplicate tensor name across CPU and native state")

        framework = get_framework_op("pytorch")
        cpu_entries = []
        native_entries = []
        for name, tensor in cpu_tensors.items():
            if tensor.device.type != "cpu":
                raise ValueError(f"{name}: expected a CPU tensor")
            cpu_entries.append(plain_entry(name, tensor))
        for name, tensor in native_tensors.items():
            if tensor.device.type != "cpu" or not tensor.is_contiguous():
                raise ValueError(f"{name}: expected a contiguous CPU tensor")
            source = framework.wrap_tensor(tensor.detach())
            dtype, shape = source.dtype, source.get_shape()
            if dtype not in (DType.F16, DType.BF16):
                raise ValueError(f"{name}: native source must be F16 or BF16")
            nbytes = SpyreBetaTensorExt._calc_physical_nbytes(shape, dtype)
            if nbytes > 4 << 30:
                raise ValueError(f"{name}: Spyre tensor exceeds byte limit")
            ext = SpyreBetaTensorExt(shape, dtype, nbytes)
            native_entries.append(
                WriteEntry(name, DType.U8, [nbytes], nbytes, (source, ext))
            )

        cpu_paths = (
            shard_paths(f"{base}-cpu", min(num_shards, len(cpu_entries)))
            if cpu_entries
            else []
        )
        native_paths = (
            shard_paths(f"{base}-native", min(num_shards, len(native_entries)))
            if native_entries
            else []
        )
        for path in cpu_paths + native_paths:
            if os.path.lexists(path):
                raise FileExistsError(path)

        def native_metadata(entries):
            return SpyreBetaSafeTensorsMetadata.to_ext(
                {entry.name: entry.source[1].to_ext_desc() for entry in entries}
            )

        cpu_plans = plan_shards(cpu_entries, cpu_paths) if cpu_paths else []
        native_plans = (
            plan_shards(native_entries, native_paths, shard_metadata=native_metadata)
            if native_paths
            else []
        )
        encoder = _get_encoder() if native_plans else None

        def fill(work):
            tensor_fill()(
                [(buf, entry) for buf, entry in work if entry.name in cpu_tensors]
            )
            for output, entry in work:
                if entry.name not in native_tensors:
                    continue
                assert encoder is not None
                source, ext = entry.source
                flat = source.get_raw().view(-1)
                for shape, runs, offset, length in _tiles_for_tensor(
                    ext, flat.element_size(), self.workspace_bytes
                ):
                    tile = _pack_tile(flat, shape, runs)
                    _encode_tile(
                        encoder,
                        output,
                        framework.wrap_tensor(tile),
                        ext.logical_dtype,
                        shape,
                        offset,
                        length,
                    )
                    del tile

        write_shards(cpu_plans + native_plans, fill, fsync=self.fsync)
        return SpyreCheckpointFiles(tuple(cpu_paths), tuple(native_paths))


class SpyreCheckpointReader:
    """Validate two rank-local shard sets, then stream each to its target.

    The runtime/device must be initialized by the caller before native loading.
    Each iterator owns its loader: exhaust it or close it if stopping early.
    Loaded tensors remain valid after the iterator closes. The batch budget
    does not count tensors retained by the caller.
    """

    def __init__(
        self,
        files: SpyreCheckpointFiles,
        *,
        device: str = "spyre:0",
        max_batch_bytes: Optional[int] = None,
    ):
        _require_staging()
        if not files.cpu and not files.native:
            raise ValueError("no checkpoint files")
        if files.native and Device.from_str(device).type != DeviceType.SPYRE:
            raise ValueError("native shards require a Spyre device")
        self.files = files
        self.device = device
        self.max_batch_bytes = max_batch_bytes
        self._validate_files()

    def _validate_files(self) -> None:
        framework = get_framework_op("pytorch")
        names: set[str] = set()
        for paths, native in ((self.files.cpu, False), (self.files.native, True)):
            if not paths:
                continue
            metas = [SafeTensorsMetadata.from_file(path, framework) for path in paths]
            validate_shard_set(metas)
            for meta in metas:
                if native:
                    if not isinstance(
                        getattr(meta, "metadata_ext", None),
                        SpyreBetaSafeTensorsMetadata,
                    ):
                        raise ValueError(f"{meta.src}: expected a Spyre beta shard")
                elif (
                    isinstance(meta.metadata, dict)
                    and DEVICE_NATIVE_FORMAT_KEY in meta.metadata
                ):
                    raise ValueError(f"{meta.src}: expected a plain CPU shard")
                overlap = names.intersection(meta.tensors)
                if overlap:
                    raise ValueError(f"duplicate checkpoint tensor: {min(overlap)}")
                names.update(meta.tensors)

    def _iterate(
        self, paths: Sequence[str], device: str, copier: str
    ) -> Iterator[tuple[str, "Tensor"]]:
        if not paths:
            return
        with closing(
            ParallelLoader(
                None,
                list(paths),
                device=device,
                copier_type=copier,
                all_local=True,
                queue_size=-1,
                use_tqdm_on_load=False,
                max_batch_bytes=self.max_batch_bytes,
                accumulate_resident=False,
            )
        ) as loader:
            with closing(loader.iterate_weights()) as tensors:
                yield from tensors

    def iter_cpu(self) -> Iterator[tuple[str, "Tensor"]]:
        return self._iterate(self.files.cpu, "cpu", "nogds")

    def iter_native(self) -> Iterator[tuple[str, "Tensor"]]:
        return self._iterate(self.files.native, self.device, "spyre")
