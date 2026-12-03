# SPDX-License-Identifier: Apache-2.0
"""Experimental checkpoint copiers."""

from typing import Optional

from ...st_types import Device, DeviceType


def get_staging_copier_policy(device: Device) -> Optional[str]:
    """Return the required copier for a supported staging device."""
    if device.type == DeviceType.SPYRE:
        return "spyre"
    return None


def register_staging_copiers() -> None:
    """Register staging copiers without loading their runtime libraries."""
    from . import spyre  # noqa: F401
