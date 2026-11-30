# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Mapping

from ...st_types import DType

if TYPE_CHECKING:
    from ...common import SafeTensorsMetadata, TensorFrame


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
    def from_original(frame: "TensorFrame", dtype: DType) -> "SpyreTensorMetadataBeta":
        """Describe the Spyre representation of a dense tensor after casting."""
        supported = SpyreTensorMetadataBeta._FORMATS.get(dtype)
        if supported is None:
            raise ValueError("unsupported Spyre dtype and format combination")
        if DType.I32 in (frame.dtype, dtype):
            if frame.dtype != dtype:
                raise ValueError(
                    "I32 conversion requires both input and output to be I32"
                )
        elif frame.dtype not in {DType.F16, DType.BF16, DType.F32, DType.F64}:
            raise ValueError(
                "conversion requires floating-point weights or I32 input and output"
            )
        return SpyreTensorMetadataBeta.from_dict(
            {
                "logical_shape": frame.shape,
                "logical_dtype": dtype.value,
                "format": supported[0],
            }
        )

    def to_dict(self) -> dict[str, list[int] | str]:
        """Serialize the logical descriptor, omitting beta defaults."""
        descriptor: dict[str, list[int] | str] = {
            "logical_shape": list(self.logical_shape)
        }
        if self.logical_dtype != DType.BF16:
            descriptor["logical_dtype"] = self.logical_dtype.value
        if self.format != "dlfloat16":
            descriptor["format"] = self.format
        return descriptor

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

    @staticmethod
    def is_supported_dtype(dtype: DType) -> bool:
        return dtype in SpyreTensorMetadataBeta._FORMATS


@dataclass(frozen=True)
class SafeTensorsMetadataSpyreBeta:
    """Spyre beta conversion metadata for one original safetensors file."""

    tensors: Mapping[str, SpyreTensorMetadataBeta]

    @staticmethod
    def from_original(
        metadata: "SafeTensorsMetadata", dtype: DType
    ) -> "SafeTensorsMetadataSpyreBeta":
        from . import DEVICE_NATIVE_FORMAT_KEY

        if (
            isinstance(metadata.metadata, dict)
            and DEVICE_NATIVE_FORMAT_KEY in metadata.metadata
        ):
            raise ValueError(f"{metadata.src}: conversion requires a plain checkpoint")
        tensors = {}
        for name, frame in metadata.tensors.items():
            tensors[name] = SpyreTensorMetadataBeta.from_original(frame, dtype)
        return SafeTensorsMetadataSpyreBeta(MappingProxyType(tensors))


class SpyreMetadataExtBeta:
    """Decode a shard's Spyre metadata without interpreting its payload bytes.

    The caller must match ``tensors`` against the standard header's storage
    keys and verify each carrier's dtype, shape and byte range before loading.
    """

    PROFILE: ClassVar[str] = "spyre.native.beta"

    @staticmethod
    def metadata(tensors: Mapping[str, SpyreTensorMetadataBeta]) -> dict[str, str]:
        """Serialize the beta tensor descriptors for one shard."""
        from . import DEVICE_NATIVE_FORMAT_KEY

        if len(tensors) > 100_000 or sum(t.nbytes for t in tensors.values()) > 1 << 40:
            raise ValueError("native shard exceeds tensor count or byte limit")
        envelope = {
            "profile": SpyreMetadataExtBeta.PROFILE,
            "overrides": {
                "tensors": {name: spec.to_dict() for name, spec in tensors.items()}
            },
        }
        return {DEVICE_NATIVE_FORMAT_KEY: json.dumps(envelope, separators=(",", ":"))}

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
