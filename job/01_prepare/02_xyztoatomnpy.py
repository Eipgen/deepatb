#!/usr/bin/env python
"""Convert XYZ geometry files into DeePKS ``atom.npy`` arrays (Bohr units)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Ensure repository-local imports work even when invoked directly from
# ``job/01_prepare`` prior to ``pip install -e .``.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from deepatb.constants import BOHR_TO_ANGSTROM

ELEMENTS = [
    "X",  # Ghost
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
]
CHARGES = {symbol: atomic_number for atomic_number, symbol in enumerate(ELEMENTS)}


def xyz_to_atom_array(xyz_path: Path) -> np.ndarray:
    """Parse one XYZ file into shape ``(1, natom, 4)`` with ``[Z, x, y, z]`` in Bohr."""

    lines = xyz_path.read_text(encoding="utf-8").splitlines()[2:]
    rows = []
    for line in lines:
        tokens = line.split()
        if not tokens:
            continue
        symbol = tokens[0]
        if symbol not in CHARGES:
            raise ValueError(f"unsupported element symbol {symbol!r} in {xyz_path}")
        coords_bohr = [float(value) / BOHR_TO_ANGSTROM for value in tokens[1:4]]
        rows.append([CHARGES[symbol], *coords_bohr])
    if not rows:
        raise ValueError(f"no atomic coordinates found in {xyz_path}")
    return np.expand_dims(np.asarray(rows, dtype=float), axis=0)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert *.xyz files in a directory to DeePKS atom.npy files"
    )
    parser.add_argument("--dir", required=True, help="directory containing *.xyz files")
    parser.add_argument(
        "--output-dir",
        default="npydata",
        help="root directory for per-system atom.npy outputs",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_arguments(argv)
    input_dir = Path(args.dir)
    output_root = Path(args.output_dir)

    xyz_files = sorted(input_dir.glob("*.xyz"))
    if not xyz_files:
        raise FileNotFoundError(f"no *.xyz files found in {input_dir}")

    for xyz_path in xyz_files:
        atom_array = xyz_to_atom_array(xyz_path)
        system_dir = output_root / xyz_path.stem
        system_dir.mkdir(parents=True, exist_ok=True)
        np.save(system_dir / "atom.npy", atom_array)


if __name__ == "__main__":
    main()
