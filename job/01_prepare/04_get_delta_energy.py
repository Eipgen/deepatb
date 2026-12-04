#!/usr/bin/env python
"""Generate energy label arrays (``e_tot``, ``e_base``, ``l_e_delta``) in Hartree."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Ensure repository-local imports work when invoked directly from ``job/01_prepare``.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from deepatb.constants import HARTREE_TO_KCAL_PER_MOL


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate DeePaTB delta-energy labels from reference and aTB energies"
    )
    parser.add_argument(
        "--input",
        default="MP2_and_aTB_energy.txt",
        help="whitespace-delimited table: <name.xyz> <ref_kcal_per_mol> <atb_hartree>",
    )
    parser.add_argument(
        "--output-dir",
        default="npydata",
        help="root directory for per-system energy label outputs",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_arguments(argv)
    input_path = Path(args.input)
    output_root = Path(args.output_dir)

    for raw_line in input_path.read_text(encoding="utf-8").splitlines():
        tokens = raw_line.split()
        if not tokens:
            continue
        system_name = Path(tokens[0]).stem
        # Reference energies in MP2_and_aTB_energy.txt are stored in kcal/mol,
        # whereas Amesp aTB baseline energies are in Hartree.
        e_ref_hartree = float(tokens[1]) / HARTREE_TO_KCAL_PER_MOL
        e_base_hartree = float(tokens[2])
        delta_e_hartree = e_ref_hartree - e_base_hartree

        system_dir = output_root / system_name
        system_dir.mkdir(parents=True, exist_ok=True)
        np.save(system_dir / "l_e_delta.npy", np.array([[delta_e_hartree]], dtype=float))
        np.save(system_dir / "e_base.npy", np.array([e_base_hartree], dtype=float))
        np.save(system_dir / "e_tot.npy", np.array([e_ref_hartree], dtype=float))
        print(system_name, e_ref_hartree, e_base_hartree, delta_e_hartree)


if __name__ == "__main__":
    main()
