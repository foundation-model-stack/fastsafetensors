#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert a local safetensors checkpoint to Spyre beta shards."""

import argparse
import json
import os
import time
from pathlib import Path

from fastsafetensors.st_types import DType
from fastsafetensors.staging.convert.spyre import convert_to_spyre


def checkpoint_paths(source: str) -> list[str]:
    """Resolve a local file, HF safetensors index, or checkpoint directory."""
    # HF snapshots symlink index and shards to extensionless blobs. Keep the
    # index's name and parent when resolving relative shard references.
    path = Path(os.path.abspath(source))
    if path.is_dir():
        index = path / "model.safetensors.index.json"
        if index.exists():
            return checkpoint_paths(str(index))
        paths = sorted(str(p) for p in path.glob("*.safetensors"))
    elif path.name.endswith(".index.json"):
        with path.open() as stream:
            names = sorted(set(json.load(stream)["weight_map"].values()))
        paths = []
        for name in names:
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"unsafe checkpoint shard path: {name}")
            paths.append(str(path.parent / name))
    else:
        paths = [str(path)]
    if not paths or any(not os.path.isfile(p) for p in paths):
        raise FileNotFoundError(f"checkpoint files not found: {source}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="checkpoint file, HF index, or directory")
    parser.add_argument("base", help="new output prefix, e.g. /output/gemma/model")
    parser.add_argument("--dtype", choices=["F16", "BF16", "F32", "I32"], default="F16")
    parser.add_argument("--num-shards", type=int, default=16)
    parser.add_argument("--fsync", action="store_true")
    parser.add_argument("--workspace-bytes", type=int, default=8 << 20)
    args = parser.parse_args()

    start = time.monotonic()
    count = 0

    def progress(name, nbytes):
        nonlocal count
        count += 1
        print(f"{count}: {name} ({nbytes} native bytes)", flush=True)

    paths = convert_to_spyre(
        checkpoint_paths(args.source),
        args.base,
        dtype=DType(args.dtype),
        num_shards=args.num_shards,
        fsync=args.fsync,
        progress=progress,
        workspace_bytes=args.workspace_bytes,
    )
    print(f"Converted {count} tensors in {time.monotonic() - start:.3f}s")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
