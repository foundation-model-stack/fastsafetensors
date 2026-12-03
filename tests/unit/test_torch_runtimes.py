# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fastsafetensors.st_types import Device


@pytest.fixture
def torch_op():
    pytest.importorskip("torch")
    from fastsafetensors.frameworks._torch import TorchOp

    return TorchOp()


def test_cpu_and_cuda_runtime_dispatch(torch_op, monkeypatch):
    import torch

    cuda = Mock()
    cuda.is_available.return_value = True
    monkeypatch.setattr(torch, "cuda", cuda)
    cpu = Device.from_str("cpu")
    torch_op.set_device(cpu)
    torch_op.synchronize(cpu)
    torch_op.synchronize_current_stream(cpu)
    assert cuda.mock_calls == []

    device = Device.from_str("cuda:1")
    torch_op.set_device(device)
    torch_op.synchronize(device)
    torch_op.synchronize_current_stream(device)
    cuda.set_device.assert_called_once_with("cuda:1")
    cuda.synchronize.assert_called_once_with("cuda:1")
    cuda.current_stream.assert_called_once_with("cuda:1")
    cuda.current_stream.return_value.synchronize.assert_called_once_with()


def test_disabled_spyre_does_not_use_cuda(torch_op, monkeypatch):
    import torch

    monkeypatch.delenv("FASTSAFETENSORS_ENABLE_STAGING", raising=False)
    cuda = Mock()
    monkeypatch.setattr(torch, "cuda", cuda)
    device = Device.from_str("spyre:0")
    torch_op.set_device(device)
    with pytest.raises(NotImplementedError, match="No PyTorch runtime for spyre:0"):
        torch_op.synchronize(device)
    with pytest.raises(NotImplementedError, match="No PyTorch runtime for spyre:0"):
        torch_op.synchronize_current_stream(device)
    assert cuda.mock_calls == []


def test_spyre_runtime_dispatch(torch_op, monkeypatch):
    if find_spec("fastsafetensors.staging") is None:
        pytest.skip("staging is not installed")

    from fastsafetensors.staging.frameworks import torch_spyre

    monkeypatch.setenv("FASTSAFETENSORS_ENABLE_STAGING", "1")
    spyre = Mock()
    target = object()
    fake_torch = SimpleNamespace(device=Mock(return_value=target), spyre=spyre)
    monkeypatch.setattr(torch_spyre, "torch", fake_torch)
    device = Device.from_str("spyre:1")
    torch_op.set_device(device)
    assert spyre.mock_calls == []

    torch_op.synchronize(device)
    torch_op.synchronize_current_stream(device)
    fake_torch.device.assert_called_with("spyre:1")
    spyre.synchronize.assert_called_once_with(target)
    spyre.current_stream.assert_called_once_with(target)
    spyre.current_stream.return_value.synchronize.assert_called_once_with()
