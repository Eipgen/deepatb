"""Compatibility helpers for loading DeePaTB's modified DeePKS checkpoints."""

from __future__ import annotations

import copy
import inspect
from pathlib import Path
from typing import Union

import numpy as np
import torch


def normalize_checkpoint(checkpoint):
    """Remove verified no-op arguments absent from the published deepks fork.

    The model bundled with this repository records ``layer_norm: false``, while
    the public Eipgen/deepks-kit branches do not declare that keyword.  Removing
    a false flag preserves the exact architecture and state dictionary.  A true
    value is rejected because silently dropping it would change the model.
    """

    normalized = copy.deepcopy(checkpoint)
    init_args = normalized.get("init_args", {})
    if "layer_norm" in init_args:
        if init_args["layer_norm"] not in (False, None):
            raise ValueError(
                "checkpoint requires layer_norm, but the published deepks CorrNet "
                "does not implement it"
            )
        init_args.pop("layer_norm")
    return normalized


def load_deepks_model(path: Union[str, Path], device: torch.device):
    """Load a CorrNet checkpoint using the installed modified deepks-kit."""

    try:
        from deepks.model import CorrNet
    except ImportError as exc:
        raise RuntimeError(
            "the modified deepks-kit is required; install the fork documented in README.md"
        ) from exc

    load_kwargs = {"map_location": device}
    if "weights_only" in inspect.signature(torch.load).parameters:
        # DeePKS stores architecture metadata in addition to tensor weights.
        load_kwargs["weights_only"] = False
    checkpoint = torch.load(Path(path), **load_kwargs)
    model = CorrNet.load_dict(normalize_checkpoint(checkpoint))
    return model.to(device).eval()


def element_constant_energy(model, atom_array: np.ndarray) -> np.ndarray:
    """Return fitted element constants with shape ``(nframe, 1)``."""

    atoms = np.asarray(atom_array)
    if atoms.ndim != 3 or atoms.shape[-1] != 4:
        raise ValueError(f"atom.npy must have shape (nframe, natom, 4); got {atoms.shape}")
    element_table = getattr(model, "elem_dict", None)
    if element_table is None:
        return np.zeros((atoms.shape[0], 1), dtype=float)

    values = []
    for frame in atoms:
        total = 0.0
        for raw_atomic_number in frame[:, 0]:
            atomic_number = round(float(raw_atomic_number))
            if atomic_number == 0:
                continue
            if atomic_number not in element_table:
                raise KeyError(
                    f"model has no fitted element constant for atomic number {atomic_number}"
                )
            total += float(element_table[atomic_number])
        values.append([total])
    return np.asarray(values)
