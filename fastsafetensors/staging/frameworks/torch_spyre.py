# SPDX-License-Identifier: Apache-2.0
"""Runtime operations for a Spyre backend already registered with PyTorch."""

import torch

from ...frameworks.torch_runtimes import TorchRuntime
from ...st_types import Device


class SpyreRuntime(TorchRuntime):
    # Keep set_device a no-op: the caller owns runtime/device initialization.
    def synchronize(self, device: Device) -> None:
        torch.spyre.synchronize(torch.device(device.as_str()))

    def synchronize_current_stream(self, device: Device) -> None:
        torch.spyre.current_stream(torch.device(device.as_str())).synchronize()


spyre_runtime = SpyreRuntime()
