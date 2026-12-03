# SPDX-License-Identifier: Apache-2.0

import sys
from contextlib import closing
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from fastsafetensors.saver import ShardSetError
from fastsafetensors.st_types import DType

if find_spec("fastsafetensors.staging") is None:
    pytest.skip("staging is not installed", allow_module_level=True)

from fastsafetensors.staging.spyre_checkpoint import (  # noqa: E402
    SpyreCheckpointFiles,
    SpyreCheckpointReader,
    SpyreCheckpointWriter,
)

torch = pytest.importorskip("torch")
st = pytest.importorskip("safetensors.torch")


@pytest.fixture(autouse=True)
def enable_staging(monkeypatch):
    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mixed_checkpoint(tmp_path, monkeypatch, dtype):
    from fastsafetensors.staging.convert.spyre import convert_to_spyre

    calls = []

    def encode(entries):
        [(output, source, shape, _)] = entries
        assert len(source) <= 512 and len(output) <= 512
        # Reference encoder for the default layout: middle, block, row, lane.
        values = torch.frombuffer(source, dtype=dtype).reshape(shape)
        if values.ndim < 2:
            values = values.reshape(1, 1, -1)
        else:
            values = values.reshape(values.shape[0], -1, values.shape[-1])
        rows, middle, cols = values.shape
        padded = torch.zeros(rows, middle, (cols + 63) // 64 * 64, dtype=dtype)
        padded[:, :, :cols] = values
        physical = padded.reshape(rows, middle, -1, 64).permute(1, 2, 0, 3)
        output[:] = physical.contiguous().view(torch.uint8).numpy().tobytes()
        calls.append(1)

    monkeypatch.setitem(
        sys.modules,
        "torch_spyre",
        SimpleNamespace(_C=SimpleNamespace(convert_buffers=encode)),
    )
    cpu = {"scale": torch.tensor(3, dtype=torch.int32), "rope": torch.arange(5.0)}
    native = {
        "weight": torch.arange(7 * 2 * 129).reshape(7, 2, 129).to(dtype),
        "bias": torch.tensor(2.0, dtype=dtype),
    }
    writer = SpyreCheckpointWriter(workspace_bytes=512)
    files = writer.save(
        str(tmp_path / "rank"), cpu_tensors=cpu, native_tensors=native, num_shards=2
    )
    assert len(files.cpu) == len(files.native) == 2
    assert len(calls) > len(native)
    reader = SpyreCheckpointReader(files)
    with closing(reader.iter_cpu()) as tensors:
        restored = dict(tensors)
    assert restored.keys() == cpu.keys()
    for name, tensor in restored.items():
        torch.testing.assert_close(tensor, cpu[name], rtol=0, atol=0)

    source = tmp_path / "plain.safetensors"
    st.save_file(native, source)
    ref = convert_to_spyre(
        [str(source)],
        str(tmp_path / "reference"),
        dtype=DType.F16 if dtype == torch.float16 else DType.BF16,
        workspace_bytes=512,
    )
    expected = st.load_file(ref[0])
    for path in files.native:
        for name, tensor in st.load_file(path).items():
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)

    with pytest.raises(ShardSetError):
        SpyreCheckpointReader(
            SpyreCheckpointFiles(cpu=files.cpu[:1], native=files.native)
        )
    with pytest.raises(ValueError, match="expected a plain CPU shard"):
        SpyreCheckpointReader(SpyreCheckpointFiles(cpu=files.native))
    with pytest.raises(ValueError, match="expected a Spyre beta shard"):
        SpyreCheckpointReader(SpyreCheckpointFiles(native=files.cpu))


def test_cpu_only_and_reject_duplicate(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_spyre", None)
    writer = SpyreCheckpointWriter()
    base = str(tmp_path / "rank")
    tensor = torch.ones(4, dtype=torch.float16)
    files = writer.save(base, cpu_tensors={"w": tensor}, native_tensors={})
    assert not list(SpyreCheckpointReader(files, device="cpu").iter_native())
    with pytest.raises(FileExistsError):
        writer.save(base, cpu_tensors={"w": tensor}, native_tensors={})
    with pytest.raises(ValueError, match="duplicate tensor name"):
        writer.save(base, cpu_tensors={"w": tensor}, native_tensors={"w": tensor})


@pytest.mark.parametrize(
    "source,error",
    [
        (lambda: torch.zeros(2, 3, dtype=torch.float16).T, "contiguous CPU"),
        (lambda: torch.empty(2, device="meta", dtype=torch.float16), "contiguous CPU"),
        (lambda: torch.zeros(2), "F16 or BF16"),
    ],
)
def test_reject_unsupported_native_source(tmp_path, source, error):
    with pytest.raises(ValueError, match=error):
        SpyreCheckpointWriter().save(
            str(tmp_path / "rank"), cpu_tensors={}, native_tensors={"w": source()}
        )
    assert not list(tmp_path.iterdir())


def test_failed_conversion_does_not_publish_cpu_state(tmp_path, monkeypatch):
    def fail(_):
        raise RuntimeError("encoder failed")

    monkeypatch.setitem(
        sys.modules,
        "torch_spyre",
        SimpleNamespace(_C=SimpleNamespace(convert_buffers=fail)),
    )
    with pytest.raises(RuntimeError, match="encoder failed"):
        SpyreCheckpointWriter().save(
            str(tmp_path / "rank"),
            cpu_tensors={"scale": torch.ones(1)},
            native_tensors={"w": torch.ones(1, dtype=torch.float16)},
        )
    assert not list(tmp_path.iterdir())
