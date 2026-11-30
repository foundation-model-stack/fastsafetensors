# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Mapping

from .spyre import SpyreMetadataExtBeta

DEVICE_NATIVE_FORMAT_KEY = "device_native_format"


def get_metadata_ext_class(profile: str) -> type[SpyreMetadataExtBeta]:
    if profile == SpyreMetadataExtBeta.PROFILE:
        return SpyreMetadataExtBeta
    raise ValueError(f"Unknown profile: {profile}")


def parse_extended_metadata(
    metadata: Mapping[str, str],
) -> SpyreMetadataExtBeta | None:
    """Decode the envelope and pass it to the selected profile."""
    if DEVICE_NATIVE_FORMAT_KEY not in metadata:
        return None

    envelope = json.loads(metadata[DEVICE_NATIVE_FORMAT_KEY])
    if not isinstance(envelope, dict) or "profile" not in envelope:
        raise ValueError(f"{DEVICE_NATIVE_FORMAT_KEY} requires profile")
    profile = envelope["profile"]
    ext_class = get_metadata_ext_class(profile)
    return ext_class(envelope)
