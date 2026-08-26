#!/usr/bin/env python
"""Generate DeePaTB descriptors and frozen-density coordinate derivatives."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Preparation scripts are commonly run from ``job/01_prepare``. Add the
# repository root explicitly so the checked-out implementation is used even
# before ``pip install -e .``.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from deepatb.amesp import parse_density_matrix, read_lines
from deepatb.basis import build_atb_molecule
from deepatb.descriptor import (
    make_eigenvalue_descriptor,
    make_eigenvalue_gradient,
    prepare_projection_integrals,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate dm_eig.npy and grad_vx.npy from Amesp aTB outputs"
    )
    parser.add_argument(
        "--dir", required=True, help="directory containing *.xyz.aop files"
    )
    parser.add_argument(
        "--xyz-list",
        default="xyzfile.raw",
        help="file containing one XYZ path per line",
    )
    parser.add_argument(
        "--output-dir", default="npydata", help="root directory for generated systems"
    )
    parser.add_argument(
        "--no-grad-vx",
        action="store_true",
        help="generate descriptors only (kept for energy-only compatibility)",
    )
    return parser.parse_args()


def load_xyz_paths(path: Path):
    """Load non-empty, non-comment paths from a raw path list."""

    with path.open("r", encoding="utf-8") as handle:
        paths = [
            Path(line.strip())
            for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]
    if not paths:
        raise ValueError(f"no XYZ paths found in {path}")
    return paths


def build_molecule(xyz_path: Path):
    """Build a PySCF molecule with the AO ordering used for Amesp density data."""

    try:
        from ase.io import read
    except ImportError as exc:
        raise RuntimeError(
            "descriptor generation requires the ase package"
        ) from exc

    atoms = read(str(xyz_path))
    return build_atb_molecule(
        atoms.get_chemical_symbols(), atoms.get_positions()
    )


def main() -> None:
    args = parse_arguments()
    xyz_paths = load_xyz_paths(Path(args.xyz_list))
    amesp_dir = Path(args.dir)
    output_root = Path(args.output_dir)

    for xyz_path in xyz_paths:
        molecule = build_molecule(xyz_path)
        amesp_output = amesp_dir / f"{xyz_path.name}.aop"
        density = parse_density_matrix(
            read_lines(amesp_output), source=amesp_output
        )
        if density.shape != (molecule.nao, molecule.nao):
            raise ValueError(
                f"AO density shape {density.shape} from {amesp_output} does not "
                f"match PySCF AO count {molecule.nao}; check AO basis and ordering"
            )

        projected_molecule, overlap_shells, derivative_shells, shell_sections = (
            prepare_projection_integrals(molecule)
        )
        descriptor = make_eigenvalue_descriptor(density, overlap_shells)
        real_atom_indices = [
            index
            for index, element in enumerate(molecule.elements)
            if not element.startswith("X")
        ]

        system_dir = output_root / xyz_path.stem
        system_dir.mkdir(parents=True, exist_ok=True)
        np.save(system_dir / "dm_eig.npy", descriptor.detach().cpu().numpy()[None])

        if not args.no_grad_vx:
            grad_vx = make_eigenvalue_gradient(
                density,
                overlap_shells,
                derivative_shells,
                molecule.aoslice_by_atom(),
                real_atom_indices,
            )
            np.save(system_dir / "grad_vx.npy", grad_vx.detach().cpu().numpy()[None])

        metadata = np.asarray(
            [
                projected_molecule.natm,
                molecule.natm,
                molecule.nao,
                sum(shell_sections),
            ],
            dtype=int,
        )
        np.savetxt(
            system_dir / "system.raw",
            metadata.reshape(1, -1),
            header="natom natom_raw nao nproj",
            fmt="%d",
        )
        generated = "dm_eig, grad_vx" if not args.no_grad_vx else "dm_eig"
        print(
            f"{xyz_path}: generated {generated}; "
            f"descriptor shape={(1, *descriptor.shape)}"
        )


if __name__ == "__main__":
    main()
