# SPDX-License-Identifier: Apache-2.0

"""Reject malformed checkpoint headers before creating tensor views."""

import json
import os
import struct
import sys
from importlib.util import find_spec

import pytest

from fastsafetensors import SafeTensorsMetadata, cpp
from fastsafetensors.st_types import DType


def _checkpoint(tmp_path, tensors, payload_size):
    header = json.dumps(tensors).encode()
    header += b" " * (-len(header) % 8)
    content = struct.pack("<Q", len(header)) + header + bytes(payload_size)
    path = tmp_path / "checkpoint.safetensors"
    path.write_bytes(content)
    return path, content


@pytest.mark.parametrize("source", ["file", "buffer"])
@pytest.mark.parametrize("shape", [[-2, -2], [-1, 0], [True], [1.0], "1"])
def test_invalid_shapes_are_rejected(tmp_path, framework, monkeypatch, source, shape):
    path, content = _checkpoint(
        tmp_path, {"w": {"dtype": "F32", "shape": shape, "data_offsets": [0, 16]}}, 16
    )
    with pytest.raises(ValueError, match="nonnegative integers"):
        if source == "file":
            SafeTensorsMetadata.from_file(str(path), framework)
        else:
            monkeypatch.setattr(
                cpp, "read_buffer", lambda ptr, n: content[ptr : ptr + n]
            )
            SafeTensorsMetadata.from_buffer(0, len(content), str(path), framework)


@pytest.mark.parametrize(
    "offsets,shape,payload_size,error",
    [
        ([4, 8], [1], 8, "InvalidOffset"),
        ([0, -4], [1], 4, "InvalidOffset"),
        ([0, 8], [1], 8, "TensorInvalidInfo"),
        ([0, 8], [2], 4, "MetadataIncompleteBuffer"),
    ],
)
def test_invalid_offsets_and_tensor_sizes(
    tmp_path, framework, offsets, shape, payload_size, error
):
    path, _ = _checkpoint(
        tmp_path,
        {"w": {"dtype": "F32", "shape": shape, "data_offsets": offsets}},
        payload_size,
    )
    with pytest.raises(Exception, match=error):
        SafeTensorsMetadata.from_file(str(path), framework)


def test_overlapping_tensor_offsets(tmp_path, framework):
    path, _ = _checkpoint(
        tmp_path,
        {
            name: {"dtype": "F32", "shape": [2], "data_offsets": offsets}
            for name, offsets in [("a", [0, 8]), ("b", [4, 12])]
        },
        12,
    )
    with pytest.raises(Exception, match="InvalidOffset"):
        SafeTensorsMetadata.from_file(str(path), framework)


@pytest.mark.parametrize(
    "content,error",
    [
        (b"short", "HeaderTooSmall"),
        (struct.pack("<Q", 100_000_001), "HeaderTooLarge"),
        (struct.pack("<Q", 16) + b"{}", "InvalidHeaderLength"),
    ],
)
def test_from_fd_rejects_invalid_header_lengths(tmp_path, framework, content, error):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(content)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        with pytest.raises(Exception, match=error):
            SafeTensorsMetadata.from_fd(fd, str(path), framework)
        os.fstat(fd)  # The caller retains ownership of the supplied descriptor.
    finally:
        os.close(fd)


def _native_checkpoint(tmp_path, declaration, offsets=(0, 128)):
    return _checkpoint(
        tmp_path,
        {
            "__metadata__": {"device_native_format": declaration},
            "w": {"dtype": "U8", "shape": [128], "data_offsets": offsets},
        },
        128,
    )


@pytest.mark.parametrize("flag", [None, "0", "true"])
def test_disabled_staging_ignores_native_declarations(
    tmp_path, framework, monkeypatch, flag
):
    if flag is None:
        monkeypatch.delenv("FASTSAFETENSORS_ENABLE_STAGING", raising=False)
    else:
        monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", flag)
    monkeypatch.setitem(sys.modules, "fastsafetensors.staging.metadata_ext", None)

    path, _ = _native_checkpoint(tmp_path, "not JSON")
    meta = SafeTensorsMetadata.from_file(str(path), framework)
    assert not hasattr(meta, "metadata_ext")
    assert meta.metadata["device_native_format"] == "not JSON"
    assert meta.tensors["w"].dtype == DType.U8


def test_enabled_staging_requires_the_package(tmp_path, framework, monkeypatch):
    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")
    monkeypatch.setitem(sys.modules, "fastsafetensors.staging", None)
    monkeypatch.delitem(
        sys.modules, "fastsafetensors.staging.metadata_ext", raising=False
    )

    path, _ = _checkpoint(tmp_path, {}, 0)
    with pytest.raises(ModuleNotFoundError, match=r"fastsafetensors\.staging"):
        SafeTensorsMetadata.from_file(str(path), framework)


def test_enabled_staging_accepts_checkpoint_without_declaration(
    tmp_path, framework, monkeypatch
):
    if find_spec("fastsafetensors.staging") is None:
        pytest.skip("staging is not installed")
    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")
    path, _ = _checkpoint(tmp_path, {}, 0)
    assert SafeTensorsMetadata.from_file(str(path), framework).metadata_ext is None


def test_physical_validation_precedes_staging(tmp_path, framework, monkeypatch):
    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")
    path, _ = _native_checkpoint(tmp_path, "not JSON", offsets=(0, 64))
    with pytest.raises(Exception, match="TensorInvalidInfo"):
        SafeTensorsMetadata.from_file(str(path), framework)


def test_enabled_staging_reports_invalid_declaration(tmp_path, framework, monkeypatch):
    if find_spec("fastsafetensors.staging") is None:
        pytest.skip("staging is not installed")
    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")
    path, _ = _native_checkpoint(tmp_path, "not JSON")
    with pytest.raises(json.JSONDecodeError):
        SafeTensorsMetadata.from_file(str(path), framework)


@pytest.mark.parametrize("source", ["file", "buffer"])
def test_staging_metadata_preserves_physical_frame(
    tmp_path, framework, monkeypatch, source
):
    if find_spec("fastsafetensors.staging") is None:
        pytest.skip("staging is not installed")
    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")
    declaration = json.dumps(
        {
            "profile": "spyre.native.beta",
            "tensors": {"w": {"logical_shape": [32], "logical_dtype": "F16"}},
        }
    )
    path, content = _native_checkpoint(tmp_path, declaration)
    if source == "file":
        meta = SafeTensorsMetadata.from_file(str(path), framework)
    else:
        monkeypatch.setattr(cpp, "read_buffer", lambda ptr, n: content[ptr : ptr + n])
        meta = SafeTensorsMetadata.from_buffer(0, len(content), str(path), framework)
    assert meta.metadata_ext is not None
    assert meta.metadata_ext.get_shape("w") == [32]
    assert meta.get_shape("w") == [32]
    frame = meta.tensors["w"]
    assert (frame.dtype, frame.shape, frame.data_offsets) == (DType.U8, [128], [0, 128])
