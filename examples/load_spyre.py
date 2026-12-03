#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Load a local Spyre beta checkpoint without retaining the full model."""

import argparse
import time
from contextlib import closing

from convert_spyre import checkpoint_paths

from fastsafetensors import ParallelLoader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="checkpoint file, HF index, or directory")
    parser.add_argument("--device", default="spyre:0")
    parser.add_argument("--host-buffer-mib", type=int, default=16)
    parser.add_argument(
        "--batch-mib", type=int, help="batch byte budget; must fit the largest tensor"
    )
    args = parser.parse_args()

    start = time.monotonic()
    count = 0
    with closing(
        ParallelLoader(
            None,
            checkpoint_paths(args.source),
            device=args.device,
            copier_type="spyre",
            bbuf_size_kb=args.host_buffer_mib << 10,
            max_batch_bytes=None if args.batch_mib is None else args.batch_mib << 20,
            queue_size=-1,
            accumulate_resident=False,
            use_tqdm_on_load=False,
        )
    ) as loader:
        with closing(loader.iterate_weights()) as weights:
            for name, tensor in weights:
                print(f"{name}: {tuple(tensor.shape)} {tensor.dtype} {tensor.device}")
                count += 1
                del tensor
    print(f"Loaded {count} tensors in {time.monotonic() - start:.3f}s")


if __name__ == "__main__":
    main()
