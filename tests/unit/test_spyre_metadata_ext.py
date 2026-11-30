# SPDX-License-Identifier: Apache-2.0

import json
from importlib.util import find_spec

import pytest

from fastsafetensors.st_types import DType

if find_spec("fastsafetensors.staging") is None:
    pytest.skip("staging is not installed", allow_module_level=True)

from fastsafetensors.staging.metadata_ext import (  # noqa: E402
    DEVICE_NATIVE_FORMAT_KEY,
    parse_extended_metadata,
)
from fastsafetensors.staging.metadata_ext.spyre import (  # noqa: E402
    SpyreMetadataExtBeta,
    SpyreTensorMetadataBeta,
)


def _metadata(overrides):
    return _envelope({"profile": "spyre.native.beta", "overrides": overrides})


def _envelope(value):
    return {DEVICE_NATIVE_FORMAT_KEY: json.dumps(value)}


def test_spyre_metadata_defaults_and_payload_size():
    metadata = _metadata({"tensors": {"some.weight": {"logical_shape": [128, 150]}}})
    metadata["spyre.producer"] = "example"
    ext = parse_extended_metadata(metadata)
    assert isinstance(ext, SpyreMetadataExtBeta)
    assert (ext.tp_size, ext.tp_rank) == (1, 0)
    tensor = ext.tensors["some.weight"]
    assert isinstance(tensor, SpyreTensorMetadataBeta)
    assert tensor.logical_shape == (128, 150)
    assert tensor.logical_dtype == DType.BF16
    assert tensor.format == "dlfloat16"
    assert tensor.nbytes == 49152


@pytest.mark.parametrize(
    "dtype,fmt,shape,expected",
    [
        ("F16", "dlfloat16", [65], 256),
        ("F32", "ieee-fp32", [3, 33], 768),
        ("I32", "int32", [], 128),
    ],
)
def test_spyre_metadata_explicit_fields(dtype, fmt, shape, expected):
    ext = parse_extended_metadata(
        _metadata(
            {
                "target": {"tp_size": 4, "tp_rank": 2},
                "tensors": {
                    "w": {"logical_shape": shape, "logical_dtype": dtype, "format": fmt}
                },
            }
        )
    )
    assert ext is not None
    assert (ext.tp_size, ext.tp_rank) == (4, 2)
    assert ext.tensors["w"].nbytes == expected


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({}, "requires tensors"),
        ({"tensors": []}, "must be an object"),
        ({"tensors": {}, "target": {"tp_size": True, "tp_rank": 0}}, "target"),
        ({"tensors": {}, "target": {"tp_size": 1, "tp_rank": 1}}, "target"),
        ({"tensors": {"w": {}}}, "descriptor fields"),
        (
            {"tensors": {"w": []}},
            r"overrides\.tensors\.<name> must be an object",
        ),
        ({"tensors": {"w": {"logical_shape": [True]}}}, "extents"),
        ({"tensors": {"w": {"logical_shape": [0]}}}, "extents"),
        ({"tensors": {"w": {"logical_shape": [1] * 17}}}, "array"),
        ({"tensors": {"w": {"logical_shape": [1 << 30, 64]}}}, "byte limit"),
        (
            {"tensors": {"w": {"logical_shape": [1], "logical_dtype": "F32"}}},
            "unsupported Spyre",
        ),
        (
            {"tensors": {"w": {"logical_shape": [1], "layout": "stick-last.v1"}}},
            "descriptor fields",
        ),
    ],
)
def test_invalid_spyre_overrides(overrides, match):
    with pytest.raises(ValueError, match=match):
        parse_extended_metadata(_metadata(overrides))


def test_invalid_envelope_json():
    with pytest.raises(json.JSONDecodeError):
        parse_extended_metadata({DEVICE_NATIVE_FORMAT_KEY: "{"})


@pytest.mark.parametrize(
    "value,match",
    [
        ([], "device_native_format requires profile"),
        ({"overrides": {}}, "device_native_format requires profile"),
        ({"profile": "spyre.native.beta"}, "Spyre metadata requires overrides"),
        ({"profile": 1}, "Unknown profile"),
    ],
)
def test_invalid_envelope(value, match):
    with pytest.raises(ValueError, match=match):
        parse_extended_metadata(_envelope(value))


@pytest.mark.parametrize("overrides", ['{"tensors":{}}', [], None])
def test_spyre_overrides_must_be_an_object(overrides):
    with pytest.raises(ValueError, match="Spyre metadata requires overrides"):
        parse_extended_metadata(_metadata(overrides))


def test_unrelated_metadata_does_not_declare_native_format():
    assert parse_extended_metadata({}) is None
    assert (
        parse_extended_metadata({"profile": "spyre.native.beta", "overrides": "{}"})
        is None
    )


def test_spyre_overrides_uses_last_value():
    encoded = (
        '{"profile":"spyre.native.beta","overrides":'
        '{"tensors":{"w":{"logical_shape":[0],"logical_shape":[65]}}}}'
    )
    ext = parse_extended_metadata({DEVICE_NATIVE_FORMAT_KEY: encoded})
    assert ext is not None
    assert ext.tensors["w"].logical_shape == (65,)


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError, match="Unknown profile"):
        parse_extended_metadata(
            _envelope({"profile": "spyre.native.v2", "overrides": {}})
        )
