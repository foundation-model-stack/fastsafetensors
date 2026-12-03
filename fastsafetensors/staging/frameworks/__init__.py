# SPDX-License-Identifier: Apache-2.0
"""Experimental framework runtime integrations."""

from typing import TYPE_CHECKING, Optional

from ...st_types import Device, DeviceType

if TYPE_CHECKING:
    from ...frameworks.torch_runtimes import TorchRuntime


def get_staging_torch_runtime(device: Device) -> Optional["TorchRuntime"]:
    """Resolve a staging runtime without importing unrelated backends."""
    if device.type == DeviceType.SPYRE:
        from .torch_spyre import spyre_runtime

        return spyre_runtime
    return None
