# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar, Mapping

from ...st_types import DType


@dataclass(frozen=True)
class SpyreTensorMetadataBeta:
    _FORMATS: ClassVar[Mapping[DType, tuple[str, int]]] = MappingProxyType(
        {
            DType.BF16: ("dlfloat16", 64),
            DType.F16: ("dlfloat16", 64),
            DType.F32: ("ieee-fp32", 32),
            DType.I32: ("int32", 32),
        }
    )
    _MAX_RANK: ClassVar[int] = 16
    _MAX_EXTENT: ClassVar[int] = (1 << 31) - 1
    _MAX_TENSOR_BYTES: ClassVar[int] = 4 << 30

    logical_shape: tuple[int, ...]
    logical_dtype: DType
    format: str
    nbytes: int

    @staticmethod
    def from_dict(descriptor: dict) -> "SpyreTensorMetadataBeta":
        if "logical_shape" not in descriptor or descriptor.keys() - {
            "logical_shape",
            "logical_dtype",
            "format",
        }:
            raise ValueError("invalid tensor descriptor fields")

        shape = descriptor["logical_shape"]
        max_rank = SpyreTensorMetadataBeta._MAX_RANK
        if not isinstance(shape, list) or len(shape) > max_rank:
            raise ValueError(
                f"logical_shape must be an array of at most {max_rank} extents"
            )
        max_extent = SpyreTensorMetadataBeta._MAX_EXTENT
        if any(
            type(extent) is not int or not 0 < extent <= max_extent for extent in shape
        ):
            raise ValueError("logical_shape extents must be positive bounded integers")

        dtype = descriptor.get("logical_dtype", "BF16")
        fmt = descriptor.get("format", "dlfloat16")
        if not isinstance(dtype, str) or not isinstance(fmt, str):
            raise ValueError("logical_dtype and format must be strings")
        logical_dtype = DType(dtype)
        supported = SpyreTensorMetadataBeta._FORMATS.get(logical_dtype)
        if supported is None or fmt != supported[0]:
            raise ValueError("unsupported Spyre dtype and format combination")

        # The beta profile fixes stick-last.v1: a scalar occupies one stick;
        # otherwise only the last axis is padded.
        stick = supported[1]
        nbytes = 128
        max_tensor_bytes = SpyreTensorMetadataBeta._MAX_TENSOR_BYTES
        if shape:
            nbytes *= (shape[-1] + stick - 1) // stick
            for extent in shape[:-1]:
                nbytes *= extent
                if nbytes > max_tensor_bytes:
                    break
        if nbytes > max_tensor_bytes:
            raise ValueError("Spyre tensor exceeds byte limit")
        return SpyreTensorMetadataBeta(tuple(shape), logical_dtype, fmt, nbytes)


class SpyreMetadataExtBeta:
    """Decode a shard's Spyre metadata without interpreting its payload bytes.

    The caller must match ``tensors`` against the standard header's storage
    keys and verify each carrier's dtype, shape and byte range before loading.
    """

    PROFILE: ClassVar[str] = "spyre.native.beta"

    def __init__(self, metadata: dict):
        profile = metadata.get("profile")
        if profile != self.PROFILE:
            raise ValueError(f"Spyre metadata requires profile {self.PROFILE}")
        overrides = metadata.get("overrides")
        if not isinstance(overrides, dict):
            raise ValueError("Spyre metadata requires overrides")
        if not {"tensors"} <= overrides.keys() <= {"tensors", "target"}:
            raise ValueError(
                "Spyre overrides requires tensors and optional target only"
            )

        target = overrides.get("target", {"tp_size": 1, "tp_rank": 0})
        size, rank = target["tp_size"], target["tp_rank"]
        if type(size) is not int or type(rank) is not int or not 0 <= rank < size:
            raise ValueError(
                "overrides.target must satisfy 0 <= tp_rank < tp_size with integers"
            )

        tensors = overrides["tensors"]
        if not isinstance(tensors, dict):
            raise ValueError(
                "overrides.tensors must be an object keyed by storage name"
            )
        parsed = {}
        for name, descriptor in tensors.items():
            if not isinstance(descriptor, dict):
                raise ValueError("overrides.tensors.<name> must be an object")
            parsed[name] = SpyreTensorMetadataBeta.from_dict(descriptor)
        self.tp_size = size
        self.tp_rank = rank
        self.tensors: Mapping[str, SpyreTensorMetadataBeta] = MappingProxyType(parsed)
