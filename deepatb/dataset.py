"""Validation of the array contract required for DeePaTB force training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np


@dataclass(frozen=True)
class ForceDatasetShape:
    """Validated dimensions of one force-training dataset."""

    frames: int
    atoms: int
    raw_atoms: int
    descriptors: int


def _load_finite(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"required force-training field is missing: {path}")
    value = np.load(path)
    if not np.isfinite(value).all():
        raise ValueError(f"{path} contains non-finite values")
    return value


def validate_force_dataset(path: Union[str, Path]) -> ForceDatasetShape:
    """Validate fields and shapes consumed by the modified deepks Reader."""

    root = Path(path)
    descriptor = _load_finite(root / "dm_eig.npy")
    if descriptor.ndim != 3:
        raise ValueError(
            f"{root / 'dm_eig.npy'} must have shape (nframe, natom, nproj); "
            f"got {descriptor.shape}"
        )
    frames, atoms, descriptors = descriptor.shape

    atom = _load_finite(root / "atom.npy")
    if atom.shape != (frames, atoms, 4):
        raise ValueError(
            f"{root / 'atom.npy'} must have shape {(frames, atoms, 4)}; got {atom.shape}"
        )

    energy = _load_finite(root / "l_e_delta.npy")
    if energy.size != frames:
        raise ValueError(
            f"{root / 'l_e_delta.npy'} contains {energy.size} values for {frames} frames"
        )

    delta_force = _load_finite(root / "l_f_delta.npy")
    if delta_force.ndim == 2:
        delta_force = delta_force[None]
    if delta_force.ndim != 3 or delta_force.shape[0] != frames or delta_force.shape[2] != 3:
        raise ValueError(
            f"{root / 'l_f_delta.npy'} must have shape "
            f"(nframe, natom_raw, 3); got {delta_force.shape}"
        )
    raw_atoms = delta_force.shape[1]

    grad_vx = _load_finite(root / "grad_vx.npy")
    expected_gradient_shape = (frames, raw_atoms, 3, atoms, descriptors)
    if grad_vx.shape != expected_gradient_shape:
        raise ValueError(
            f"{root / 'grad_vx.npy'} must have shape {expected_gradient_shape}; "
            f"got {grad_vx.shape}"
        )

    metadata_path = root / "system.raw"
    if metadata_path.exists():
        metadata = np.loadtxt(metadata_path, dtype=int).reshape(-1)
        if metadata.size < 4:
            raise ValueError(f"{metadata_path} must contain natom natom_raw nao nproj")
        expected_metadata = (atoms, raw_atoms, descriptors)
        actual_metadata = (int(metadata[0]), int(metadata[1]), int(metadata[-1]))
        if actual_metadata != expected_metadata:
            raise ValueError(
                f"{metadata_path} reports (natom, natom_raw, nproj)={actual_metadata}, "
                f"but arrays require {expected_metadata}"
            )

    return ForceDatasetShape(frames, atoms, raw_atoms, descriptors)


def load_dataset_paths(raw_file: Union[str, Path]):
    """Load non-empty dataset paths from a DeepKS raw path list."""

    raw_file = Path(raw_file)
    with raw_file.open("r", encoding="utf-8") as handle:
        paths = [
            Path(line.strip())
            for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]
    if not paths:
        raise ValueError(f"no dataset paths found in {raw_file}")
    return paths
