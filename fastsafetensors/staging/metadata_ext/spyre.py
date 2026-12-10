# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import dataclass
from math import prod
from typing import ClassVar, Mapping

from ...common import TensorFrame
from ...st_types import DTYPE_SIZES, DType


@dataclass(frozen=True)
class SpyreBetaTensorExt:
    logical_shape: list[int]
    logical_dtype: DType
    physical_nbytes: int

    def to_ext_desc(self) -> dict[str, list[int] | str]:
        return {
            "logical_shape": self.logical_shape,
            "logical_dtype": self.logical_dtype.value,
            # "physical_nbytes": self.physical_nbytes, # not needed: can be derived from shape/dtype
        }

    @staticmethod
    def _calc_physical_nbytes(logical_shape: list[int], logical_dtype: DType) -> int:
        if not logical_shape:
            return 128
        if len(logical_shape) > 16 or any(
            type(extent) is not int or not 0 < extent < 1 << 31
            for extent in logical_shape
        ):
            raise ValueError("invalid Spyre logical shape")
        lanes = 128 // int(DTYPE_SIZES[logical_dtype])
        sticks = (logical_shape[-1] + lanes - 1) // lanes
        return 128 * prod(logical_shape[:-1]) * sticks

    @staticmethod
    def from_extended(frame: TensorFrame, ext_desc: dict) -> "SpyreBetaTensorExt":
        if len(frame.shape) != 1 or frame.dtype != DType.U8:
            raise ValueError("Spyre beta profile only supports rank-1 U8 tensors")
        logical_shape = ext_desc.get("logical_shape", frame.shape)
        if not isinstance(logical_shape, list):
            raise ValueError("logical_shape must be an array")

        logical_dtype = DType(ext_desc.get("logical_dtype", frame.dtype.value))
        if logical_dtype not in [DType.BF16, DType.F16, DType.F32, DType.I32]:
            raise ValueError("unsupported Spyre dtype")

        nbytes = SpyreBetaTensorExt._calc_physical_nbytes(logical_shape, logical_dtype)
        if nbytes > 4 << 30:
            raise ValueError("Spyre tensor exceeds byte limit")
        if (
            frame.shape != [nbytes]
            or frame.data_offsets[1] - frame.data_offsets[0] != nbytes
        ):
            raise ValueError(
                f"Spyre tensor {logical_shape} {logical_dtype} requires {nbytes} bytes, "
                f"but the U8 carrier does not match"
            )
        return SpyreBetaTensorExt(logical_shape, logical_dtype, nbytes)

    @staticmethod
    def from_plain(
        frame: TensorFrame, dtype: DType | None = None
    ) -> "SpyreBetaTensorExt":
        logical_dtype = frame.dtype if dtype is None else dtype
        nbytes = SpyreBetaTensorExt._calc_physical_nbytes(frame.shape, logical_dtype)
        return SpyreBetaTensorExt(frame.shape, logical_dtype, nbytes)


@dataclass(frozen=True)
class SpyreBetaSafeTensorsMetadata:
    """Spyre beta conversion metadata for one original safetensors file."""

    PROFILE: ClassVar[str] = "spyre.native.beta"
    tensor_exts: Mapping[str, SpyreBetaTensorExt]

    def get_tensor_exts(self, name: str) -> SpyreBetaTensorExt | None:
        return self.tensor_exts.get(name)

    def get_shape(self, name: str) -> list[int] | None:
        spec = self.get_tensor_exts(name)
        return list(spec.logical_shape) if spec is not None else None

    @staticmethod
    def to_ext(tensor_exts: Mapping[str, dict[str, list[int] | str]]) -> dict[str, str]:
        from . import DEVICE_NATIVE_FORMAT_KEY

        envelope = {
            "profile": SpyreBetaSafeTensorsMetadata.PROFILE,
            "tensors": {name: tensor_ext for name, tensor_ext in tensor_exts.items()},
        }
        return {
            DEVICE_NATIVE_FORMAT_KEY: json.dumps(envelope, separators=(",", ":")),
        }

    @staticmethod
    def profile_key() -> str:
        return SpyreBetaSafeTensorsMetadata.PROFILE

    @staticmethod
    def from_extended(
        frames: Mapping[str, TensorFrame], tensor_exts: Mapping[str, dict]
    ) -> "SpyreBetaSafeTensorsMetadata":
        if not isinstance(tensor_exts, dict) or tensor_exts.keys() != frames.keys():
            raise ValueError("Spyre descriptors must match the shard tensor names")
        if any(not isinstance(desc, dict) for desc in tensor_exts.values()):
            raise ValueError("Spyre tensor descriptors must be objects")
        return SpyreBetaSafeTensorsMetadata(
            {
                name: SpyreBetaTensorExt.from_extended(frame, tensor_exts[name])
                for name, frame in frames.items()
            }
        )

    @staticmethod
    def from_plain(frames: Mapping[str, TensorFrame]) -> "SpyreBetaSafeTensorsMetadata":
        return SpyreBetaSafeTensorsMetadata(
            {
                name: SpyreBetaTensorExt.from_plain(frame)
                for name, frame in frames.items()
            }
        )
