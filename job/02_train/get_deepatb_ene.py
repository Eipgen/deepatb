#!/usr/bin/env python
"""Evaluate DeePaTB total energies for dataset directories."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from deepatb.model_io import element_constant_energy, load_deepks_model


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Get DeePaTB output energy")
    parser.add_argument("--model", default="model.pth", help="path to model")
    parser.add_argument(
        "--raw", default="valid.raw", help="path list of DeePaTB dataset directories"
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return torch.device(name)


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


def main() -> None:
    args = parse_arguments()
    device = choose_device(args.device)
    model = load_deepks_model(args.model, device)
    parameter = next(model.parameters())

    for system_dir in dataset_paths(Path(args.raw)):
        descriptor = torch.as_tensor(
            np.load(system_dir / "dm_eig.npy"),
            device=device,
            dtype=parameter.dtype,
        )
        with torch.no_grad():
            correction = model(descriptor).cpu().numpy().reshape(-1, 1)
        base = np.load(system_dir / "e_base.npy").reshape(-1, 1)
        atoms = np.load(system_dir / "atom.npy")
        total = base + correction + element_constant_energy(model, atoms)
        for frame, energy in enumerate(total.reshape(-1)):
            suffix = f"[{frame}]" if total.shape[0] > 1 else ""
            print(f"{system_dir.name}{suffix} {energy:.12f}")


if __name__ == "__main__":
    main()
