#!/usr/bin/env python
"""Evaluate DeePaTB total energies and frozen-density analytic forces."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from deepatb.force import as_force_frames, compute_force_correction
from deepatb.model_io import element_constant_energy, load_deepks_model


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict DeePaTB energy and frozen-density analytic force"
    )
    parser.add_argument("--model", default="model.pth")
    parser.add_argument("--raw", default="valid.raw", help="dataset paths, one per line")
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="PyTorch device; auto uses CUDA when available",
    )
    parser.add_argument(
        "--save-results",
        action="store_true",
        help="save e_deepatb.npy and f_deepatb.npy in every dataset directory",
    )
    return parser.parse_args()


def dataset_paths(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        paths = [
            Path(line.strip())
            for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]
    if not paths:
        raise ValueError(f"no dataset paths found in {path}")
    return paths


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return torch.device(name)


def main() -> None:
    args = parse_arguments()
    device = choose_device(args.device)
    model = load_deepks_model(Path(args.model), device)
    print(f"# device={device}", file=sys.stderr)
    if device.type == "cuda":
        print(f"# gpu={torch.cuda.get_device_name(device)}", file=sys.stderr)

    for system_dir in dataset_paths(Path(args.raw)):
        descriptor = np.load(system_dir / "dm_eig.npy")
        grad_vx = np.load(system_dir / "grad_vx.npy")
        base_force = as_force_frames(
            np.load(system_dir / "f_base.npy"), name=str(system_dir / "f_base.npy")
        )
        base_energy = np.load(system_dir / "e_base.npy").reshape(-1, 1)
        atoms = np.load(system_dir / "atom.npy")

        correction_energy_tensor, correction_force_tensor = compute_force_correction(
            model, descriptor, grad_vx
        )
        correction_energy = correction_energy_tensor.detach().cpu().numpy().reshape(-1, 1)
        correction_force = correction_force_tensor.detach().cpu().numpy()
        if base_force.shape != correction_force.shape:
            raise ValueError(
                f"base/correction force shape mismatch in {system_dir}: "
                f"{base_force.shape} != {correction_force.shape}"
            )
        if base_energy.shape != correction_energy.shape:
            raise ValueError(
                f"base/correction energy shape mismatch in {system_dir}: "
                f"{base_energy.shape} != {correction_energy.shape}"
            )

        total_energy = (
            base_energy + correction_energy + element_constant_energy(model, atoms)
        )
        total_force = base_force + correction_force
        if args.save_results:
            np.save(system_dir / "e_deepatb.npy", total_energy)
            np.save(system_dir / "f_deepatb.npy", total_force)

        result = {
            "system": str(system_dir),
            "energy_base_hartree": base_energy.reshape(-1).tolist(),
            "energy_correction_hartree": correction_energy.reshape(-1).tolist(),
            "energy_total_hartree": total_energy.reshape(-1).tolist(),
            "force_base_hartree_per_bohr": base_force.tolist(),
            "force_correction_hartree_per_bohr": correction_force.tolist(),
            "force_total_hartree_per_bohr": total_force.tolist(),
        }
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
