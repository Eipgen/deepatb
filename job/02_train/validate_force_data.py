#!/usr/bin/env python
"""Fail fast when force-training arrays are missing or shape-inconsistent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from deepatb.dataset import load_dataset_paths, validate_force_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate DeePaTB force datasets")
    parser.add_argument("--raw", nargs="+", required=True, help="one or more path-list files")
    args = parser.parse_args()

    total_systems = 0
    total_frames = 0
    for raw_file in args.raw:
        for dataset in load_dataset_paths(raw_file):
            shape = validate_force_dataset(dataset)
            total_systems += 1
            total_frames += shape.frames
            print(
                f"{dataset}: frames={shape.frames}, atoms={shape.atoms}, "
                f"raw_atoms={shape.raw_atoms}, descriptors={shape.descriptors}"
            )
    print(f"validated {total_systems} systems and {total_frames} frames")


if __name__ == "__main__":
    main()
