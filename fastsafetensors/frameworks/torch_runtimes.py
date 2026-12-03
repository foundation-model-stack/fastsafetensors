# SPDX-License-Identifier: Apache-2.0
"""Device selection and synchronization for PyTorch backends."""

from typing import Optional

import torch

from ..common import staging_enabled
from ..st_types import Device, DeviceType


class TorchRuntime:
    def set_device(self, device: Device) -> None:
        """Select the device when required by the backend's load path."""

    def synchronize(self, device: Device) -> None:
        """Wait for work on the device. CPU operations are synchronous."""

    def synchronize_current_stream(self, device: Device) -> None:
        """Wait for work on the device's current stream."""
        self.synchronize(device)


class CudaRuntime(TorchRuntime):
    def set_device(self, device: Device) -> None:
        torch.cuda.set_device(device.as_str())

    def synchronize(self, device: Device) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize(device.as_str())

    def synchronize_current_stream(self, device: Device) -> None:
        torch.cuda.current_stream(device.as_str()).synchronize()


_BUILTIN_RUNTIMES = {DeviceType.CPU: TorchRuntime(), DeviceType.CUDA: CudaRuntime()}


def get_torch_runtime(device: Device) -> Optional[TorchRuntime]:
    runtime = _BUILTIN_RUNTIMES.get(device.type)
    if runtime is not None:
        return runtime
    if staging_enabled():
        from ..staging.frameworks import get_staging_torch_runtime

        return get_staging_torch_runtime(device)
    return None


def require_torch_runtime(device: Device) -> TorchRuntime:
    runtime = get_torch_runtime(device)
    if runtime is None:
        raise NotImplementedError(f"No PyTorch runtime for {device.as_str()}")
    return runtime
