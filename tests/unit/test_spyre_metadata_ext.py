# SPDX-License-Identifier: Apache-2.0

import json
from importlib.util import find_spec

import pytest

from fastsafetensors.common import SafeTensorsMetadata, TensorFrame
from fastsafetensors.st_types import DType

if find_spec("fastsafetensors.staging") is None:
    pytest.skip("staging is not installed", allow_module_level=True)

from fastsafetensors.staging.metadata_ext import DEVICE_NATIVE_FORMAT_KEY  # noqa: E402
from fastsafetensors.staging.metadata_ext.spyre import (  # noqa: E402
    SpyreBetaSafeTensorsMetadata,
    SpyreBetaTensorExt,
)


@pytest.mark.parametrize(
    "shape,dtype,nbytes",
    [
        ([], DType.F16, 128),
        ([65], DType.BF16, 256),
        ([3, 33], DType.F32, 768),
        ([2, 3], DType.I32, 256),
    ],
)
def test_spyre_shard_metadata_round_trip(framework, monkeypatch, shape, dtype, nbytes):
    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")
    original = TensorFrame(DType.F64, shape, [0, 0], [], [], False)
    spec = SpyreBetaTensorExt.from_plain(original, dtype)
    assert spec.physical_nbytes == nbytes
    metadata = SpyreBetaSafeTensorsMetadata.to_ext({"w": spec.to_ext_desc()})
    assert json.loads(metadata[DEVICE_NATIVE_FORMAT_KEY]) == {
        "profile": "spyre.native.beta",
        "tensors": {"w": {"logical_shape": shape, "logical_dtype": dtype.value}},
    }
    header = {
        "__metadata__": metadata,
        "w": {"dtype": "U8", "shape": [nbytes], "data_offsets": [0, nbytes]},
    }
    loaded = SafeTensorsMetadata(json.dumps(header), 1024, 1024 + nbytes, framework)
    assert loaded.metadata_ext.tensor_exts["w"] == spec
    assert loaded.tensors["w"].shape == [nbytes]
