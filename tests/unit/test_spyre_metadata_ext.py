# SPDX-License-Identifier: Apache-2.0

import json
import sys
from contextlib import closing
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from fastsafetensors.common import SafeTensorsMetadata, TensorFrame
from fastsafetensors.copier import registry
from fastsafetensors.file_buffer import FilesBufferOnDevice
from fastsafetensors.loader import BaseSafeTensorsFileLoader
from fastsafetensors.st_types import Device, DType
from fastsafetensors.tensor_factory import LazyTensorFactory

if find_spec("fastsafetensors.staging") is None:
    pytest.skip("staging is not installed", allow_module_level=True)

from fastsafetensors.staging.metadata_ext import DEVICE_NATIVE_FORMAT_KEY  # noqa: E402
from fastsafetensors.staging.metadata_ext.spyre import (  # noqa: E402
    SpyreBetaSafeTensorsMetadata,
    SpyreBetaTensorExt,
)


def test_staging_copier_registration(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_spyre", None)
    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")
    registry.get_copier_class("nogds")
    assert registry._copier_class_registry["spyre"].__name__ == "SpyreCopier"

    # The registration is cached by Python; disabling staging still hides it.
    monkeypatch.delenv("FASTSAFETENSORS_ENABLE_STAGING")
    assert registry.get_copier_class("spyre") is registry.CopierInterface
    device = Device.from_str("spyre:0")
    with pytest.raises(ValueError, match="FASTSAFETENSORS_ENABLE_STAGING=1"):
        registry.select_copier("spyre", device)
    with pytest.raises(ValueError, match="FASTSAFETENSORS_ENABLE_STAGING=1"):
        registry.create_copier_constructor("spyre", device)


@pytest.mark.parametrize(
    "enabled,requested,error",
    [
        (True, None, None),
        (True, "spyre", None),
        (True, "gds", "requires copier 'spyre'"),
        (False, None, "FASTSAFETENSORS_ENABLE_STAGING=1"),
        (False, "spyre", "FASTSAFETENSORS_ENABLE_STAGING=1"),
    ],
)
def test_loader_staging_copier_selection(
    framework, monkeypatch, enabled, requested, error
):
    import fastsafetensors.loader as loader_mod

    device = Device.from_str("spyre:0")
    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1" if enabled else "0")
    monkeypatch.setattr(loader_mod, "get_framework_op", lambda _: framework)
    monkeypatch.setattr(framework, "get_device", lambda name, pg: Device.from_str(name))
    calls = []

    def probe(name, target, **kwargs):
        assert target == device
        calls.append(name)
        return True

    def fail_numa(*args):
        pytest.fail("A staging device must not use CUDA/HIP NUMA lookup")

    monkeypatch.setattr(registry, "load_and_init_and_check_copier", probe)
    monkeypatch.setattr(loader_mod, "get_device_numa_node", fail_numa)
    monkeypatch.setattr(loader_mod, "gl_set_numa", False)
    opts = dict(device="spyre:0", copier_type=requested, nogds=True, use_fgds=True)
    if error is not None:
        with pytest.raises(ValueError, match=error):
            loader_mod.SafeTensorsFileLoader(None, **opts)
        assert calls == []
    else:
        with closing(loader_mod.SafeTensorsFileLoader(None, **opts)) as loader:
            assert loader.copier_class.__name__ == "SpyreCopier"
        assert calls == ["spyre"]


def test_staging_device_without_copier_policy(monkeypatch):
    from fastsafetensors.staging import copier

    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")
    monkeypatch.setattr(copier, "get_staging_copier_policy", lambda device: None)
    with pytest.raises(ValueError, match="No staging copier policy.*spyre:0"):
        registry.resolve_copier_type(Device.from_str("spyre:0"), None)


def test_spyre_tensor_filter_preserves_gaps(framework, monkeypatch, tmp_path):
    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")
    from fastsafetensors.staging.copier.spyre import SpyreCopier

    names = ("a", "skip", "b", "c")
    header = {
        "__metadata__": SpyreBetaSafeTensorsMetadata.to_ext(
            {name: {"logical_shape": [64], "logical_dtype": "F16"} for name in names}
        ),
        **{
            name: {
                "dtype": "U8",
                "shape": [128],
                "data_offsets": [i * 128, (i + 1) * 128],
            }
            for i, name in enumerate(names)
        },
    }
    encoded = json.dumps(header).encode()
    path = tmp_path / "spyre.safetensors"
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + bytes(512))

    # Exercise the real range selection without requiring the Spyre runtime.
    monkeypatch.setitem(
        registry._copier_library_loaders, "spyre", lambda *a, **kw: None
    )
    selections = []

    def record_selection(self, *args, **kwargs):
        selections.append(list(self.names))
        return {}

    monkeypatch.setattr(SpyreCopier, "wait_io", record_selection)
    with closing(
        BaseSafeTensorsFileLoader(
            None, Device.from_str("cpu"), "spyre", framework=framework.get_name()
        )
    ) as loader:
        loader.add_filenames({0: [str(path)]})
        for keep, expected in [
            (lambda n: n != "skip", ["a", "b", "c"]),
            (lambda n: False, []),
            (None, list(names)),
        ]:
            loader.set_tensor_filter(keep)
            with closing(loader.copy_files_to_device()) as buffers:
                assert list(buffers.key_to_rank_lidx) == expected
            assert selections[-1] == expected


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
    assert isinstance(loaded.metadata_ext, SpyreBetaSafeTensorsMetadata)
    assert loaded.metadata_ext.get_tensor_exts("w") == spec
    assert loaded.metadata_ext.get_shape("w") == shape
    assert loaded.tensors["w"].shape == [nbytes]
    factory = SimpleNamespace(metadata=loaded, tensors={})
    buffers = FilesBufferOnDevice(
        {0: [factory]}, framework.get_process_group(None), framework
    )
    assert buffers.get_shape("w") == shape


def test_local_tensor_operations_use_logical_tensors(framework, monkeypatch):
    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")
    metadata = SpyreBetaSafeTensorsMetadata.to_ext(
        {
            "a": {"logical_shape": [2, 65], "logical_dtype": "F16"},
            "b": {"logical_shape": [2, 33], "logical_dtype": "F16"},
        }
    )
    header = {
        "__metadata__": metadata,
        "a": {"dtype": "U8", "shape": [512], "data_offsets": [0, 512]},
        "b": {"dtype": "U8", "shape": [256], "data_offsets": [512, 768]},
    }
    loaded = SafeTensorsMetadata(json.dumps(header), 1024, 1792, framework)
    cpu = Device.from_str("cpu")
    factory = LazyTensorFactory(loaded, cpu, 0, True, 1, 0, None, framework)
    # Stand in for the logical tensors returned by the Spyre copier.
    factory.tensors = {
        name: framework.get_empty_tensor(loaded.get_shape(name), DType.F16, cpu)
        for name in loaded.tensors
    }
    pg = framework.get_process_group(None)
    buffers = FilesBufferOnDevice({0: [factory]}, pg, framework, auto_mem_delete=False)
    assert buffers.get_sharded_wrapped("a", dim=1) is factory.tensors["a"]
    assert buffers.push_tensor("a", dst_rank=0) is factory.tensors["a"].get_raw()
    assert buffers.get_multi_cols(["a", "b"], dim=1).get_shape() == [2, 98]
    assert (
        buffers.get_tensor_wrapped("a", device=cpu, dtype=DType.F32).dtype == DType.F32
    )


@pytest.mark.parametrize("shape", [[True], [0], [1] * 17, [1 << 31], [1 << 30, 64]])
def test_invalid_logical_shape(shape):
    frame = TensorFrame(DType.U8, [128], [0, 128], [1], [0], False)
    with pytest.raises(ValueError, match="logical shape|byte limit"):
        SpyreBetaTensorExt.from_extended(
            frame, {"logical_shape": shape, "logical_dtype": "F16"}
        )


@pytest.mark.parametrize(
    "dtype,shape,offsets",
    [
        (DType.U8, [256], [0, 256]),
        (DType.U8, [128], [0, 127]),
        (DType.U8, [], [0, 1]),
        (DType.F16, [64], [0, 128]),
    ],
)
def test_rejects_mismatching_carrier(dtype, shape, offsets):
    frame = TensorFrame(dtype, shape, offsets, [], [], False)
    with pytest.raises(ValueError, match="U8"):
        SpyreBetaTensorExt.from_extended(
            frame, {"logical_shape": [64], "logical_dtype": "F16"}
        )


def test_requires_exact_storage_keys():
    frame = TensorFrame(DType.U8, [128], [0, 128], [1], [0], False)
    with pytest.raises(ValueError, match="match the shard tensor names"):
        SpyreBetaSafeTensorsMetadata.from_extended({"w": frame}, {})
