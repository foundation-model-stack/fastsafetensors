# SPDX-License-Identifier: Apache-2.0

import itertools
import json
import runpy
import sys
from importlib.util import find_spec
from math import prod
from pathlib import Path
from types import SimpleNamespace

import pytest

from fastsafetensors.st_types import DType

if find_spec("fastsafetensors.staging") is None:
    pytest.skip("staging is not installed", allow_module_level=True)

from fastsafetensors.staging.convert import spyre as native  # noqa: E402
from fastsafetensors.staging.metadata_ext import (  # noqa: E402
    DEVICE_NATIVE_FORMAT_KEY,
    parse_extended_metadata,
)

torch = pytest.importorskip("torch")
st = pytest.importorskip("safetensors.torch")


def _encode(values, shape, stick):
    """Reference mapping, with host numeric bytes in place of Spyre encoding."""
    width = values.element_size()
    raw = values.reshape(-1).view(torch.uint8).numpy().tobytes()
    blocks = (shape[-1] + stick - 1) // stick if shape else 1
    rows = shape[0] if len(shape) > 1 else 1
    result = bytearray(prod(shape[1:-1]) * blocks * rows * 128)
    for i, coord in enumerate(itertools.product(*(range(n) for n in shape))):
        middle = 0
        for axis, index in enumerate(coord[1:-1], 1):
            middle = middle * shape[axis] + index
        col = coord[-1] if coord else 0
        row = coord[0] if len(coord) > 1 else 0
        offset = ((middle * blocks + col // stick) * rows + row) * 128
        offset += (col % stick) * width
        result[offset : offset + width] = raw[i * width : (i + 1) * width]
    return result


@pytest.mark.parametrize("shape", [[], [4097], [71, 129], [3, 2, 5, 131], [129, 2]])
@pytest.mark.parametrize(
    "dtype,torch_dtype,stick",
    [
        (DType.F16, torch.float16, 64),
        (DType.BF16, torch.bfloat16, 64),
        (DType.F32, torch.float32, 32),
        (DType.I32, torch.int32, 32),
    ],
)
def test_bounded_conversion(tmp_path, monkeypatch, shape, dtype, torch_dtype, stick):
    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")
    source = tmp_path / "in.safetensors"
    if dtype == DType.I32:
        # Include negative values and values that would lose precision in FP32.
        values = (torch.arange(prod(shape), dtype=torch.int32) % 23 - 1) * 16_777_217
    else:
        values = torch.arange(prod(shape), dtype=torch.float64) % 23
    values = values.reshape(shape)
    st.save_file({"w": values}, source, metadata={"profile": "application-value"})
    calls = []
    read_into = native._read_into

    def bounded_read(stream, buffer, offset):
        assert len(buffer) <= 512
        read_into(stream, buffer, offset)

    def encode(entries):
        [(output, src, tile_shape, tile_dtype)] = entries
        assert 0 < len(output) <= 512
        assert 0 < len(src) <= 512
        assert tile_dtype == dtype.value
        tile = torch.frombuffer(src, dtype=torch_dtype)
        output[:] = _encode(tile, tile_shape, stick)
        calls.append(len(output))

    monkeypatch.setattr(native, "_read_into", bounded_read)
    monkeypatch.setitem(
        sys.modules,
        "torch_spyre",
        SimpleNamespace(_C=SimpleNamespace(convert_buffers=encode)),
    )
    paths = native.convert_to_spyre(
        [str(source)],
        str(tmp_path / "out"),
        dtype=dtype,
        num_shards=1,
        workspace_bytes=512,
    )
    with st.safe_open(paths[0], framework="pt") as checkpoint:
        metadata = checkpoint.metadata()
        ext = parse_extended_metadata(metadata)
        assert ext is not None
        assert (
            json.loads(metadata[DEVICE_NATIVE_FORMAT_KEY])["profile"]
            == "spyre.native.beta"
        )
        spec = ext.tensors["w"]
        assert spec.logical_shape == tuple(shape)
        assert spec.logical_dtype == dtype
        if dtype == DType.I32:
            assert spec.format == "int32"
        payload = checkpoint.get_tensor("w")
        assert payload.dtype == torch.uint8 and list(payload.shape) == [spec.nbytes]
        assert payload.numpy().tobytes() == _encode(
            values.to(torch_dtype), shape, stick
        )
    assert len(calls) > 1 if shape else len(calls) == 1


@pytest.mark.parametrize(
    "source_dtype,target_dtype",
    [(torch.int32, DType.F32), (torch.float32, DType.I32), (torch.int64, DType.I32)],
)
def test_converter_rejects_casts_to_or_from_i32(
    tmp_path, monkeypatch, source_dtype, target_dtype
):
    source = tmp_path / "in.safetensors"
    st.save_file({"w": torch.ones(4, dtype=source_dtype)}, source)
    monkeypatch.setitem(sys.modules, "torch_spyre", None)
    with pytest.raises(
        ValueError, match="I32 conversion requires both input and output"
    ):
        native.convert_to_spyre(
            [str(source)], str(tmp_path / "out"), dtype=target_dtype, num_shards=1
        )
    assert not list(tmp_path.glob("out*"))


def test_converter_rejects_native_source_even_when_staging_is_disabled(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("FASTSAFETENSORS_ENABLE_STAGING", raising=False)
    source = tmp_path / "in.safetensors"
    st.save_file(
        {"w": torch.ones(4)}, source, metadata={DEVICE_NATIVE_FORMAT_KEY: "{}"}
    )
    with pytest.raises(ValueError, match="requires a plain checkpoint"):
        native.convert_to_spyre([str(source)], str(tmp_path / "out"), num_shards=1)
    assert not list(tmp_path.glob("out*"))


def test_converter_cleans_up_after_encoder_failure(tmp_path, monkeypatch):
    source = tmp_path / "in.safetensors"
    st.save_file({"w": torch.ones(4)}, source)

    def fail(entries):
        raise RuntimeError("conversion failed")

    monkeypatch.setitem(
        sys.modules,
        "torch_spyre",
        SimpleNamespace(_C=SimpleNamespace(convert_buffers=fail)),
    )
    with pytest.raises(RuntimeError, match="conversion failed"):
        native.convert_to_spyre([str(source)], str(tmp_path / "out"), num_shards=1)
    assert not list(tmp_path.glob("out*"))


def test_checkpoint_paths_preserves_index_location(tmp_path):
    example = Path(__file__).resolve().parents[2] / "examples" / "convert_spyre.py"
    checkpoint_paths = runpy.run_path(str(example))["checkpoint_paths"]
    shard = tmp_path / "one.safetensors"
    shard.touch()
    blob = tmp_path / "blob"
    index = tmp_path / "model.safetensors.index.json"
    index.symlink_to(blob.name)
    blob.write_text(json.dumps({"weight_map": {"a": shard.name, "b": shard.name}}))
    assert checkpoint_paths(str(tmp_path)) == [str(shard)]
    blob.write_text(json.dumps({"weight_map": {"a": "../outside.safetensors"}}))
    with pytest.raises(ValueError, match="unsafe"):
        checkpoint_paths(str(index))
