# SPDX-License-Identifier: Apache-2.0

import json

from ...common import SafeTensorsMetadata
from .spyre import SpyreBetaSafeTensorsMetadata

DEVICE_NATIVE_FORMAT_KEY = "device_native_format"
ext_classes: dict[str, type[SpyreBetaSafeTensorsMetadata]] = {
    SpyreBetaSafeTensorsMetadata.profile_key(): SpyreBetaSafeTensorsMetadata,
}


def parse_extended_metadata(
    metadata: SafeTensorsMetadata,
) -> SpyreBetaSafeTensorsMetadata | None:
    """Decode the envelope and pass it to the selected profile."""
    if not isinstance(metadata.metadata, dict):
        return None
    envelope = json.loads(metadata.metadata.get(DEVICE_NATIVE_FORMAT_KEY, "{}"))
    if not isinstance(envelope, dict):
        return None
    ext_class = ext_classes.get(envelope.get("profile", ""))
    if ext_class is None:
        return None
    return ext_class.from_extended(metadata.tensors, envelope["tensors"])
