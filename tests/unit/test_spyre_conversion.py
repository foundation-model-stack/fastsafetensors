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
from fastsafetensors.staging.metadata_ext import DEVICE_NATIVE_FORMAT_KEY  # noqa: E402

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


@pytest.mark.parametrize(
    "shape,source_dtype,workspace_bytes,whole",
    [
        ([], torch.float64, 512, True),
        ([2, 3, 65], torch.float64, 4096, True),
        ([2, 2, 32], torch.float32, 512, True),  # Exactly at both bounds.
        ([2, 2, 64], torch.float64, 512, False),  # Only the input exceeds the bound.
        ([2, 3, 2], torch.float64, 512, False),  # Only the output exceeds the bound.
        ([4097], torch.float64, 512, False),
        ([71, 129], torch.float64, 512, False),
        ([3, 2, 5, 131], torch.float64, 512, False),
        ([129, 2], torch.float64, 512, False),
    ],
)
@pytest.mark.parametrize(
    "dtype,torch_dtype",
    [(DType.F16, torch.float16), (DType.BF16, torch.bfloat16)],
)
def test_bounded_conversion(
    tmp_path,
    monkeypatch,
    shape,
    source_dtype,
    workspace_bytes,
    whole,
    dtype,
    torch_dtype,
):
    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")
    source = tmp_path / "in.safetensors"
    values = (torch.arange(prod(shape), dtype=source_dtype) % 23).reshape(shape)
    st.save_file({"w": values}, source, metadata={"profile": "application-value"})
    reads, calls = [], []
    read_into = native._read_into

    def bounded_read(stream, buffer, offset):
        assert len(buffer) <= workspace_bytes
        reads.append(len(buffer))
        read_into(stream, buffer, offset)

    def encode(entries):
        [(output, src, tile_shape, tile_dtype)] = entries
        assert 0 < len(output) <= workspace_bytes
        assert 0 < len(src) <= workspace_bytes
        assert tile_dtype == dtype.value
        tile = torch.frombuffer(src, dtype=torch_dtype)
        output[:] = _encode(tile, tile_shape, 64)
        calls.append(tile_shape)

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
        workspace_bytes=workspace_bytes,
    )
    with st.safe_open(paths[0], framework="pt") as checkpoint:
        envelope = json.loads(checkpoint.metadata()[DEVICE_NATIVE_FORMAT_KEY])
        assert envelope["profile"] == "spyre.native.beta"
        assert envelope["tensors"]["w"] == {
            "logical_shape": shape,
            "logical_dtype": dtype.value,
        }
        payload = checkpoint.get_tensor("w")
        expected = _encode(values.to(torch_dtype), shape, 64)
        assert payload.dtype == torch.uint8 and list(payload.shape) == [len(expected)]
        assert payload.numpy().tobytes() == expected
    if whole:
        assert reads == [values.numel() * values.element_size()]
        assert calls == [shape]
    else:
        assert len(calls) > 1


@pytest.mark.parametrize("source_dtype", [torch.int32, torch.int64])
def test_converter_rejects_integer_source(tmp_path, monkeypatch, source_dtype):
    source = tmp_path / "in.safetensors"
    st.save_file({"w": torch.ones(4, dtype=source_dtype)}, source)
    monkeypatch.setitem(
        sys.modules,
        "torch_spyre",
        SimpleNamespace(
            _C=SimpleNamespace(convert_buffers=lambda _: pytest.fail("encoded"))
        ),
    )
    with pytest.raises(ValueError, match="requires floating-point weights"):
        native.convert_to_spyre([str(source)], str(tmp_path / "out"))
    assert not list(tmp_path.glob("out*"))


def test_converter_skips_native_source(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")
    source = tmp_path / "in.safetensors"
    envelope = {
        "profile": "spyre.native.beta",
        "tensors": {"w": {"logical_shape": [4], "logical_dtype": "F16"}},
    }
    st.save_file(
        {"w": torch.zeros(128, dtype=torch.uint8)},
        source,
        metadata={DEVICE_NATIVE_FORMAT_KEY: json.dumps(envelope)},
    )
    monkeypatch.setitem(
        sys.modules,
        "torch_spyre",
        SimpleNamespace(
            _C=SimpleNamespace(convert_buffers=lambda _: pytest.fail("encoded"))
        ),
    )
    assert native.convert_to_spyre([str(source)], str(tmp_path / "out")) == []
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
        native.convert_to_spyre([str(source)], str(tmp_path / "out"))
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
