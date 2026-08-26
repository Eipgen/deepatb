#!/usr/bin/env python
"""Generate aTB base, reference, and delta force labels in Hartree/Bohr."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from deepatb.amesp import parse_cartesian_force, read_lines
from deepatb.force import convert_force, load_force, save_force_labels


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare f_base.npy, f_ref.npy, and l_f_delta.npy"
    )
    parser.add_argument("--xyz-list", default="xyzfile.raw")
    parser.add_argument("--dataset-root", default="npydata")
    parser.add_argument("--amesp-dir", default="file")
    parser.add_argument(
        "--amesp-suffix",
        default=".xyz.aop",
        help="suffix appended to the XYZ stem for Amesp outputs",
    )
    parser.add_argument(
        "--reference-dir",
        help=(
            "directory containing <system><reference-suffix>; if omitted, "
            "use f_ref.npy in each dataset"
        ),
    )
    parser.add_argument("--reference-suffix", default=".npy")
    parser.add_argument("--amesp-force-unit", default="hartree/bohr")
    parser.add_argument("--reference-force-unit", default="hartree/bohr")
    parser.add_argument(
        "--amesp-force-is-gradient",
        action="store_true",
        help="negate the Amesp table because it contains dE/dR instead of force",
    )
    parser.add_argument(
        "--reference-force-is-gradient",
        action="store_true",
        help="negate reference arrays because they contain dE/dR instead of force",
    )
    return parser.parse_args()


def xyz_paths(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return [
            Path(line.strip())
            for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]


def atom_count(system_dir: Path) -> int:
    atom_path = system_dir / "atom.npy"
    atoms = np.load(atom_path)
    if atoms.ndim != 3 or atoms.shape[-1] != 4:
        raise ValueError(f"{atom_path} must have shape (nframe, natom, 4)")
    if atoms.shape[0] != 1:
        raise ValueError(
            f"{atom_path} has {atoms.shape[0]} frames, but one Amesp output only "
            "provides one force frame"
        )
    return atoms.shape[1]


def main() -> None:
    args = parse_arguments()
    dataset_root = Path(args.dataset_root)
    amesp_dir = Path(args.amesp_dir)
    reference_dir = Path(args.reference_dir) if args.reference_dir else None

    paths = xyz_paths(Path(args.xyz_list))
    if not paths:
        raise ValueError(f"no XYZ paths found in {args.xyz_list}")

    for xyz_path in paths:
        name = xyz_path.stem
        system_dir = dataset_root / name
        natom = atom_count(system_dir)
        amesp_output = amesp_dir / f"{name}{args.amesp_suffix}"
        base_force = parse_cartesian_force(
            read_lines(amesp_output), natom, source=amesp_output
        )
        if args.amesp_force_is_gradient:
            base_force = -base_force
        base_force = convert_force(base_force, args.amesp_force_unit)

        reference_path = (
            reference_dir / f"{name}{args.reference_suffix}"
            if reference_dir is not None
            else system_dir / "f_ref.npy"
        )
        reference_force = load_force(reference_path)
        if args.reference_force_is_gradient:
            reference_force = -reference_force
        reference_force = convert_force(
            reference_force, args.reference_force_unit
        )

        outputs = save_force_labels(system_dir, reference_force, base_force)
        max_delta = np.max(np.abs(reference_force - base_force))
        print(
            f"{name}: saved {', '.join(str(path) for path in outputs.values())}; "
            f"max |delta force|={max_delta:.6e} Hartree/Bohr"
        )


if __name__ == "__main__":
    main()
