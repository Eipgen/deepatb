"""NN correction potential required by a self-consistent DeePaTB backend.

This module implements the backend-independent part of strict analytic forces:
the correction energy and its AO-density derivative.  Amesp must call this at
each SCF iteration and add the returned matrix to its effective Hamiltonian.
The bundled Amesp executable does not expose that callback, so this module is a
tested integration boundary rather than a hidden frozen-density approximation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, Tuple, Union

import numpy as np
import torch

from .descriptor import make_eigenvalue_descriptor


class CorrectionModel(Protocol):
    """Minimal neural-network interface used by the correction functional."""

    def __call__(self, descriptor: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class DensityCorrection:
    """Correction energy and AO potential for one density matrix."""

    energy: torch.Tensor
    descriptor: torch.Tensor
    potential: torch.Tensor


def _model_device_dtype(model, fallback: torch.Tensor) -> Tuple[torch.device, torch.dtype]:
    try:
        parameter = next(model.parameters())
    except (AttributeError, StopIteration):
        return fallback.device, fallback.dtype
    return parameter.device, parameter.dtype


def evaluate_density_correction(
    model: CorrectionModel,
    density: Union[np.ndarray, torch.Tensor],
    overlap_shells: Sequence[Union[np.ndarray, torch.Tensor]],
    *,
    create_graph: bool = False,
) -> DensityCorrection:
    """Return ``E_NN[D]`` and ``V_NN = dE_NN/dD`` for one AO density.

    The returned potential is symmetrized because Amesp varies a Hermitian
    density matrix.  Its units are Hartree when the density matrix is
    dimensionless and the model returns Hartree.
    """

    density_tensor = torch.as_tensor(density)
    device, dtype = _model_device_dtype(model, density_tensor)
    density_tensor = density_tensor.to(device=device, dtype=dtype).detach()
    if density_tensor.ndim != 2 or density_tensor.shape[0] != density_tensor.shape[1]:
        raise ValueError(
            f"density must have shape (nao, nao); got {tuple(density_tensor.shape)}"
        )
    density_tensor.requires_grad_(True)
    overlaps = [torch.as_tensor(value, device=device, dtype=dtype) for value in overlap_shells]
    descriptor = make_eigenvalue_descriptor(density_tensor, overlaps)
    energy = model(descriptor.unsqueeze(0))
    (potential,) = torch.autograd.grad(
        energy,
        density_tensor,
        grad_outputs=torch.ones_like(energy),
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    potential = 0.5 * (potential + potential.transpose(-1, -2))
    return DensityCorrection(
        energy=energy,
        descriptor=descriptor,
        potential=potential,
    )
