#!/usr/bin/env python
"""Report separate energy and force metrics for a trained DeePaTB model."""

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

from deepatb.dataset import load_dataset_paths, validate_force_dataset
from deepatb.force import compute_force_correction
from deepatb.metrics import error_metrics
from deepatb.model_io import element_constant_energy, load_deepks_model


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return torch.device(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DeePaTB force-training metrics")
    parser.add_argument("--model", default="model.pth")
    parser.add_argument("--raw", required=True)
    parser.add_argument("--split", default="dataset")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    device = choose_device(args.device)
    model = load_deepks_model(args.model, device)
    predicted_energies = []
    target_energies = []
    predicted_forces = []
    target_forces = []

    for dataset in load_dataset_paths(args.raw):
        validate_force_dataset(dataset)
        descriptor = np.load(dataset / "dm_eig.npy")
        grad_vx = np.load(dataset / "grad_vx.npy")
        correction_energy, correction_force = compute_force_correction(
            model, descriptor, grad_vx
        )
        atoms = np.load(dataset / "atom.npy")
        predicted_energies.append(
            correction_energy.detach().cpu().numpy().reshape(-1, 1)
            + element_constant_energy(model, atoms)
        )
        target_energies.append(np.load(dataset / "l_e_delta.npy").reshape(-1, 1))
        predicted_forces.append(correction_force.detach().cpu().numpy())
        target_forces.append(np.load(dataset / "l_f_delta.npy").reshape(correction_force.shape))

    energy = error_metrics(
        np.concatenate(predicted_energies), np.concatenate(target_energies)
    )
    force = error_metrics(
        np.concatenate(predicted_forces), np.concatenate(target_forces)
    )
    print(
        json.dumps(
            {
                "split": args.split,
                "device": str(device),
                "energy_hartree": energy.__dict__,
                "force_hartree_per_bohr": force.__dict__,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
