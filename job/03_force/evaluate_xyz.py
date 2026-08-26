#!/usr/bin/env python
"""Run Amesp and evaluate DeePaTB energy and frozen-density analytic force."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from deepatb.amesp_response import run_post_scf_response
from deepatb.amesp_runner import run_atb
from deepatb.basis import build_atb_molecule
from deepatb.descriptor import (
    make_eigenvalue_descriptor,
    make_eigenvalue_gradient,
    prepare_projection_integrals,
)
from deepatb.force import compute_force_correction
from deepatb.model_io import element_constant_energy, load_deepks_model
from deepatb.self_consistent import evaluate_density_correction


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one XYZ geometry with Amesp + DeePaTB"
    )
    parser.add_argument("--xyz", required=True, help="input XYZ in Angstrom")
    parser.add_argument(
        "--model", default=str(REPOSITORY_ROOT / "job" / "02_train" / "model.pth")
    )
    parser.add_argument(
        "--amesp",
        default=str(REPOSITORY_ROOT / "Amesp" / "Bin" / "amesp"),
        help="Amesp executable",
    )
    parser.add_argument(
        "--amesp-method",
        default="aTB",
        choices=("aTB", "aTB1", "aTB2", "aTBBH"),
        help="aTB-family method; current official Amesp builds require aTB1/aTB2",
    )
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--multiplicity", type=int, default=1)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--energy-only",
        action="store_true",
        help="skip Amesp and NN force evaluation (used by finite differences)",
    )
    parser.add_argument(
        "--plain-energy",
        action="store_true",
        help="print only the Hartree total energy; requires --energy-only",
    )
    parser.add_argument(
        "--workdir",
        help="preserve Amesp input/output in this directory instead of a temporary directory",
    )
    parser.add_argument(
        "--force-output",
        help="optional .npy path for the total force in Hartree/Bohr",
    )
    parser.add_argument(
        "--response-mode",
        choices=("frozen", "amesp-gdb"),
        default="frozen",
        help=(
            "frozen omits density response; amesp-gdb uses the version-locked "
            "experimental post-SCF Amesp response interface"
        ),
    )
    return parser.parse_args()


def read_xyz(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError(f"invalid XYZ file: {path}")
    natom = int(lines[0].strip())
    atom_lines = lines[2 : 2 + natom]
    if len(atom_lines) != natom:
        raise ValueError(f"XYZ file {path} is truncated")
    symbols = []
    coordinates = []
    for line in atom_lines:
        fields = line.split()
        if len(fields) < 4:
            raise ValueError(f"malformed XYZ atom line: {line}")
        symbols.append(fields[0])
        coordinates.append([float(value) for value in fields[1:4]])
    return symbols, np.asarray(coordinates, dtype=float)


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return torch.device(name)


def evaluate(args: argparse.Namespace, workdir: Path):
    symbols, coordinates = read_xyz(Path(args.xyz))
    amesp = run_atb(
        symbols,
        coordinates,
        workdir,
        executable=args.amesp,
        method=args.amesp_method,
        charge=args.charge,
        multiplicity=args.multiplicity,
        force=not args.energy_only,
    )
    molecule = build_atb_molecule(symbols, coordinates)
    if amesp.density.shape != (molecule.nao, molecule.nao):
        raise ValueError(
            f"Amesp density shape {amesp.density.shape} does not match "
            f"PySCF AO shape {(molecule.nao, molecule.nao)}"
        )

    _, overlap_shells, derivative_shells, _ = prepare_projection_integrals(molecule)
    descriptor = make_eigenvalue_descriptor(amesp.density, overlap_shells)[None]
    device = choose_device(args.device)
    model = load_deepks_model(args.model, device)
    parameter = next(model.parameters())
    descriptor = descriptor.to(device=device, dtype=parameter.dtype)

    atomic_data = np.concatenate(
        [
            molecule.atom_charges().reshape(1, -1, 1),
            molecule.atom_coords(unit="Bohr").reshape(1, molecule.natm, 3),
        ],
        axis=-1,
    )
    if args.energy_only:
        with torch.no_grad():
            correction_energy = model(descriptor).cpu().numpy().reshape(-1, 1)
        correction_force = None
        explicit_correction_force = None
        response_force = None
        total_force = None
    else:
        real_atom_indices = [
            index
            for index, element in enumerate(molecule.elements)
            if not element.startswith("X")
        ]
        grad_vx = make_eigenvalue_gradient(
            amesp.density,
            overlap_shells,
            derivative_shells,
            molecule.aoslice_by_atom(),
            real_atom_indices,
        )[None]
        correction_energy_tensor, explicit_force_tensor = compute_force_correction(
            model, descriptor, grad_vx
        )
        correction_energy = correction_energy_tensor.detach().cpu().numpy().reshape(-1, 1)
        explicit_correction_force = explicit_force_tensor.detach().cpu().numpy()[0]
        response_force = None
        if args.response_mode == "amesp-gdb":
            density_correction = evaluate_density_correction(
                model, amesp.density, overlap_shells
            )
            if not torch.allclose(
                density_correction.energy,
                correction_energy_tensor,
                atol=1.0e-10,
                rtol=1.0e-8,
            ):
                raise RuntimeError(
                    "descriptor and density-potential energy evaluations disagree"
                )
            response = run_post_scf_response(
                symbols,
                coordinates,
                density_correction.potential.detach().cpu().numpy(),
                workdir / "amesp_response",
                executable=args.amesp,
                method=args.amesp_method,
                charge=args.charge,
                multiplicity=args.multiplicity,
            )
            response_force = response.response_force
        correction_force = explicit_correction_force.copy()
        if response_force is not None:
            correction_force += response_force
        total_force = amesp.force + correction_force

    total_energy = (
        amesp.energy
        + correction_energy
        + element_constant_energy(model, atomic_data)
    )
    return {
        "method": (
            "post-SCF DeePaTB analytic response (experimental Amesp/GDB)"
            if args.response_mode == "amesp-gdb" and not args.energy_only
            else "frozen-density DeePaTB"
        ),
        "device": str(device),
        "energy_base_hartree": amesp.energy,
        "energy_correction_hartree": float(correction_energy[0, 0]),
        "energy_total_hartree": float(total_energy[0, 0]),
        "force_base_hartree_per_bohr": None
        if amesp.force is None
        else amesp.force.tolist(),
        "force_correction_hartree_per_bohr": None
        if correction_force is None
        else correction_force.tolist(),
        "force_correction_explicit_hartree_per_bohr": None
        if explicit_correction_force is None
        else explicit_correction_force.tolist(),
        "force_correction_response_hartree_per_bohr": None
        if response_force is None
        else response_force.tolist(),
        "force_total_hartree_per_bohr": None
        if total_force is None
        else total_force.tolist(),
        "amesp_output": str(amesp.output_path),
    }


def main() -> None:
    args = parse_arguments()
    if args.plain_energy and not args.energy_only:
        raise ValueError("--plain-energy requires --energy-only")
    if args.energy_only and args.response_mode != "frozen":
        raise ValueError("--response-mode applies only when forces are evaluated")

    if args.workdir:
        result = evaluate(args, Path(args.workdir))
    else:
        with tempfile.TemporaryDirectory(prefix="deepatb-single-point-") as temporary:
            result = evaluate(args, Path(temporary))
            # Temporary Amesp output is intentionally not advertised as a
            # persistent artifact in the returned JSON.
            result["amesp_output"] = None

    if args.plain_energy:
        print(f"{result['energy_total_hartree']:.16f}")
    else:
        if args.force_output:
            if result["force_total_hartree_per_bohr"] is None:
                raise ValueError("--force-output is unavailable with --energy-only")
            np.save(
                args.force_output,
                np.asarray(result["force_total_hartree_per_bohr"], dtype=float)[None],
            )
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
