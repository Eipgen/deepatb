"""Force-unit handling, labels, and differentiable NN force contraction."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Union

import numpy as np
import torch

from .constants import FORCE_TO_HARTREE_PER_BOHR


class EnergyModel(Protocol):
    """Minimal model interface needed for force evaluation."""

    def __call__(self, descriptor: torch.Tensor) -> torch.Tensor: ...


def normalize_force_unit(unit: str) -> str:
    """Normalize common spelling variants without guessing physical units."""

    normalized = unit.strip().lower().replace(" ", "")
    normalized = normalized.replace("ångström", "angstrom")
    normalized = normalized.replace("ångstrom", "angstrom")
    aliases = {
        "ha/bohr": "hartree/bohr",
        "hartree/ang": "hartree/angstrom",
        "eh/ang": "eh/angstrom",
        "ev/ang": "ev/angstrom",
        "kcal/mol/ang": "kcal/mol/angstrom",
    }
    return aliases.get(normalized, normalized)


def convert_force(
    force: np.ndarray,
    from_unit: str,
    to_unit: str = "hartree/bohr",
) -> np.ndarray:
    """Convert force arrays between explicitly supported units."""

    source = normalize_force_unit(from_unit)
    target = normalize_force_unit(to_unit)
    try:
        source_factor = FORCE_TO_HARTREE_PER_BOHR[source]
    except KeyError as exc:
        raise ValueError(f"unsupported force unit: {from_unit!r}") from exc
    try:
        target_factor = FORCE_TO_HARTREE_PER_BOHR[target]
    except KeyError as exc:
        raise ValueError(f"unsupported force unit: {to_unit!r}") from exc
    return np.asarray(force, dtype=float) * source_factor / target_factor


def as_force_frames(force: np.ndarray, *, name: str = "force") -> np.ndarray:
    """Normalize one or more force frames to ``(nframe, natom, 3)``."""

    array = np.asarray(force, dtype=float)
    if array.ndim == 2 and array.shape[-1] == 3:
        array = array[None, ...]
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(
            f"{name} must have shape (natom, 3) or (nframe, natom, 3); got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def load_force(path: Union[str, Path]) -> np.ndarray:
    """Load a force array from ``.npy`` or whitespace-delimited text."""

    path = Path(path)
    if path.suffix.lower() == ".npy":
        data = np.load(path)
    else:
        data = np.loadtxt(path)
    return as_force_frames(data, name=str(path))


def save_force_labels(
    system_dir: Union[str, Path],
    reference_force: np.ndarray,
    base_force: np.ndarray,
) -> dict[str, Path]:
    """Validate and save reference, base, and delta force labels."""

    reference = as_force_frames(reference_force, name="reference_force")
    base = as_force_frames(base_force, name="base_force")
    if reference.shape != base.shape:
        raise ValueError(
            f"reference/base force shape mismatch: {reference.shape} != {base.shape}"
        )

    output_dir = Path(system_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "f_ref": output_dir / "f_ref.npy",
        "f_base": output_dir / "f_base.npy",
        "l_f_delta": output_dir / "l_f_delta.npy",
    }
    np.save(outputs["f_ref"], reference)
    np.save(outputs["f_base"], base)
    np.save(outputs["l_f_delta"], reference - base)
    return outputs


def _model_reference(model: EnergyModel, descriptor: torch.Tensor) -> tuple[torch.device, torch.dtype]:
    try:
        parameter = next(model.parameters())  # type: ignore[attr-defined]
    except (AttributeError, StopIteration):
        return descriptor.device, descriptor.dtype
    return parameter.device, parameter.dtype


def compute_force_correction(
    model: EnergyModel,
    descriptor: Union[torch.Tensor, np.ndarray],
    grad_vx: Union[torch.Tensor, np.ndarray],
    *,
    create_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate NN correction energy and frozen-density analytic force.

    ``grad_vx`` follows the DeePKS layout
    ``(nframe, derivative_atom, xyz, descriptor_atom, descriptor)``.
    The contraction remains differentiable with respect to model parameters
    when ``create_graph`` is true, which is required for force training.
    """

    descriptor_tensor = torch.as_tensor(descriptor)
    device, dtype = _model_reference(model, descriptor_tensor)
    descriptor_tensor = descriptor_tensor.to(device=device, dtype=dtype).detach()
    descriptor_tensor.requires_grad_(True)
    grad_tensor = torch.as_tensor(grad_vx, device=device, dtype=dtype)

    if descriptor_tensor.ndim != 3:
        raise ValueError(
            "descriptor must have shape (nframe, natom, nproj); "
            f"got {tuple(descriptor_tensor.shape)}"
        )
    expected = (
        descriptor_tensor.shape[0],
        None,
        3,
        descriptor_tensor.shape[1],
        descriptor_tensor.shape[2],
    )
    if (
        grad_tensor.ndim != 5
        or grad_tensor.shape[0] != expected[0]
        or grad_tensor.shape[2] != expected[2]
        or grad_tensor.shape[3] != expected[3]
        or grad_tensor.shape[4] != expected[4]
    ):
        raise ValueError(
            "grad_vx must have shape (nframe, natom_raw, 3, natom, nproj); "
            f"got {tuple(grad_tensor.shape)}"
        )

    energy = model(descriptor_tensor)
    (energy_gradient,) = torch.autograd.grad(
        energy,
        descriptor_tensor,
        grad_outputs=torch.ones_like(energy),
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    correction_force = -torch.einsum(
        "...bxap,...ap->...bx", grad_tensor, energy_gradient
    )
    return energy, correction_force
