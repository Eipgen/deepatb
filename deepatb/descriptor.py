"""Projected-density descriptors and their explicit coordinate derivatives.

The coordinate derivative implemented here is the DeePKS ``grad_vx`` term at
fixed AO density.  It includes movement of both the atom-centered AO basis and
the atom-centered projection basis, but deliberately excludes density response
``dD/dR``.  The latter requires a self-consistent backend or a response solver.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

_ZETA = 1.5 ** np.asarray([17, 13, 10, 7, 5, 3, 2, 1, 0, -1, -2, -3])
_COEFFICIENT = np.diag(np.ones(_ZETA.size)) - np.diag(
    np.ones(_ZETA.size - 1), k=1
)
_PROJECT_TABLE = np.concatenate([_ZETA.reshape(-1, 1), _COEFFICIENT], axis=1)

# Twelve radial functions for each s, p, and d channel.  This is the 108-value
# projection basis used by the existing DeePaTB model and training data.
DEFAULT_PROJECT_BASIS = [
    [angular_momentum, *_PROJECT_TABLE.tolist()] for angular_momentum in range(3)
]


def load_projection_basis(
    basis: Optional[Union[str, Path, np.ndarray, Sequence]] = None,
) -> Sequence:
    """Load a projection basis in the compact format used by DeePKS."""

    if basis is None:
        return DEFAULT_PROJECT_BASIS
    if isinstance(basis, np.ndarray) and basis.ndim == 2:
        return [[angular_momentum, *basis.tolist()] for angular_momentum in range(3)]
    if not isinstance(basis, (str, Path)):
        return basis

    path = Path(basis)
    if path.suffix == ".npy":
        table = np.load(path)
        return [[angular_momentum, *table.tolist()] for angular_momentum in range(3)]
    if path.suffix == ".npz":
        tables = np.load(path)
        return [
            [
                int(name.split("_L")[-1]) if "_L" in name else index,
                *table.tolist(),
            ]
            for index, (name, table) in enumerate(tables.items())
        ]
    raise ValueError(
        "named PySCF projection bases are not accepted here because DeePaTB "
        "requires the exact compact projection basis used during training"
    )


def get_shell_sections(basis: Optional[Union[str, Path, np.ndarray, Sequence]] = None) -> List[int]:
    """Return the number of magnetic components in each radial shell."""

    loaded = load_projection_basis(basis)
    sections: List[int] = []
    for angular_momentum, contraction, *_ in loaded:
        radial_count = contraction if isinstance(contraction, int) else len(contraction) - 1
        sections.extend([2 * int(angular_momentum) + 1] * int(radial_count))
    return sections


def _as_tensor(value: Union[np.ndarray, torch.Tensor], *, reference: Optional[torch.Tensor] = None) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if reference is not None:
        tensor = tensor.to(device=reference.device, dtype=reference.dtype)
    elif not tensor.is_floating_point():
        tensor = tensor.to(dtype=torch.float64)
    return tensor


def make_projected_density(
    density: Union[np.ndarray, torch.Tensor],
    overlap_shells: Sequence[Union[np.ndarray, torch.Tensor]],
) -> Tuple[torch.Tensor, ...]:
    """Build atom-centered projected density matrices shell by shell.

    ``density`` may contain leading batch dimensions and ends in ``(nao, nao)``.
    Each overlap shell has shape ``(nao, natom, shell_size)``.
    """

    density_tensor = _as_tensor(density)
    if density_tensor.ndim < 2 or density_tensor.shape[-1] != density_tensor.shape[-2]:
        raise ValueError(f"density must end in a square matrix; got {tuple(density_tensor.shape)}")

    projected = []
    for overlap in overlap_shells:
        overlap_tensor = _as_tensor(overlap, reference=density_tensor)
        if overlap_tensor.ndim != 3 or overlap_tensor.shape[0] != density_tensor.shape[-1]:
            raise ValueError(
                "overlap shell must have shape (nao, natom, shell_size); "
                f"got {tuple(overlap_tensor.shape)}"
            )
        projected.append(
            torch.einsum(
                "rap,...rs,saq->...apq",
                overlap_tensor,
                density_tensor,
                overlap_tensor,
            )
        )
    if not projected:
        raise ValueError("at least one overlap shell is required")
    return tuple(projected)


def make_eigenvalue_descriptor(
    density: Union[np.ndarray, torch.Tensor],
    overlap_shells: Sequence[Union[np.ndarray, torch.Tensor]],
) -> torch.Tensor:
    """Return concatenated eigenvalues of projected density matrices."""

    projected_shells = make_projected_density(density, overlap_shells)
    return torch.cat([torch.linalg.eigvalsh(projected) for projected in projected_shells], dim=-1)


def make_projected_density_gradient(
    density: Union[np.ndarray, torch.Tensor],
    overlap_shells: Sequence[Union[np.ndarray, torch.Tensor]],
    overlap_derivative_shells: Sequence[Union[np.ndarray, torch.Tensor]],
    ao_slices_by_atom: Union[np.ndarray, torch.Tensor],
    real_atom_indices: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, ...]:
    """Return ``dP/dR`` at fixed AO density.

    The output shell layout is
    ``(derivative_atom, xyz, projection_atom, shell_size, shell_size)``.
    ``overlap_derivative_shells`` contains ``<d AO / dx | projection>``;
    translational invariance supplies derivatives with respect to the two basis
    centers, following the analytic DeePKS gradient derivation.
    """

    density_tensor = _as_tensor(density)
    if density_tensor.ndim != 2 or density_tensor.shape[0] != density_tensor.shape[1]:
        raise ValueError(f"density must have shape (nao, nao); got {tuple(density_tensor.shape)}")
    if len(overlap_shells) != len(overlap_derivative_shells):
        raise ValueError("overlap and derivative shell counts differ")

    ao_slices = np.asarray(ao_slices_by_atom, dtype=int)
    if ao_slices.ndim != 2 or ao_slices.shape[1] < 4:
        raise ValueError("ao_slices_by_atom must have shape (natom, >=4)")
    atom_count = ao_slices.shape[0]

    first_overlap = _as_tensor(overlap_shells[0], reference=density_tensor)
    projection_atom_count = first_overlap.shape[1]
    if real_atom_indices is None:
        real_atom_indices = list(range(projection_atom_count))
    real_atom_indices = list(real_atom_indices)
    if len(real_atom_indices) != projection_atom_count:
        raise ValueError(
            "real_atom_indices must map every projection atom to one molecule atom"
        )

    gradients = []
    for overlap, overlap_derivative in zip(overlap_shells, overlap_derivative_shells):
        overlap_tensor = _as_tensor(overlap, reference=density_tensor)
        derivative_tensor = _as_tensor(overlap_derivative, reference=density_tensor)
        if derivative_tensor.shape != (3, *overlap_tensor.shape):
            raise ValueError(
                "overlap derivative shell must have shape (3, nao, natom, shell_size); "
                f"got {tuple(derivative_tensor.shape)}"
            )
        if overlap_tensor.shape[1] != projection_atom_count:
            raise ValueError("all overlap shells must contain the same projection atoms")

        shell_size = overlap_tensor.shape[-1]
        gradient = density_tensor.new_zeros(
            (atom_count, 3, projection_atom_count, shell_size, shell_size)
        )
        projection_center_term = torch.einsum(
            "xrap,rs,saq->xapq",
            derivative_tensor,
            density_tensor,
            overlap_tensor,
        )

        for projection_atom, molecule_atom in enumerate(real_atom_indices):
            if not 0 <= molecule_atom < atom_count:
                raise ValueError(f"invalid real atom index: {molecule_atom}")
            ao_begin, ao_end = ao_slices[molecule_atom, 2:4]
            gradient[molecule_atom] -= torch.einsum(
                "xrap,rs,saq->xapq",
                derivative_tensor[:, ao_begin:ao_end],
                density_tensor[ao_begin:ao_end],
                overlap_tensor,
            )
            gradient[molecule_atom, :, projection_atom] += projection_center_term[
                :, projection_atom
            ]

        # The second overlap factor contributes the transpose of the first.
        gradients.append(gradient + gradient.transpose(-1, -2))
    return tuple(gradients)


def projected_eigenvalue_gradient(
    projected_density_shells: Sequence[torch.Tensor],
    projected_density_gradient_shells: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Contract ``dP/dR`` with symmetric-eigenvalue derivatives.

    For a normalized eigenvector ``u_v``, ``d lambda_v = u_v^T dP u_v``.
    This avoids materializing a large generic autograd Jacobian while retaining
    the ordering returned by ``torch.linalg.eigvalsh``.
    """

    if len(projected_density_shells) != len(projected_density_gradient_shells):
        raise ValueError("projected density and gradient shell counts differ")
    shell_gradients = []
    for projected, gradient in zip(
        projected_density_shells, projected_density_gradient_shells
    ):
        if projected.ndim != 3:
            raise ValueError("projected density must have shape (natom, shell, shell)")
        if gradient.ndim != 5:
            raise ValueError(
                "projected density gradient must have shape "
                "(natom_raw, 3, natom, shell, shell)"
            )
        _, eigenvectors = torch.linalg.eigh(projected)
        shell_gradients.append(
            torch.einsum(
                "bxapq,apv,aqv->bxav", gradient, eigenvectors, eigenvectors
            )
        )
    if not shell_gradients:
        raise ValueError("at least one projected density shell is required")
    return torch.cat(shell_gradients, dim=-1)


def make_eigenvalue_gradient(
    density: Union[np.ndarray, torch.Tensor],
    overlap_shells: Sequence[Union[np.ndarray, torch.Tensor]],
    overlap_derivative_shells: Sequence[Union[np.ndarray, torch.Tensor]],
    ao_slices_by_atom: Union[np.ndarray, torch.Tensor],
    real_atom_indices: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Return DeePKS-compatible ``grad_vx = d(dm_eig)/dR``."""

    density_tensor = _as_tensor(density)
    projected = make_projected_density(density_tensor, overlap_shells)
    projected_gradient = make_projected_density_gradient(
        density_tensor,
        overlap_shells,
        overlap_derivative_shells,
        ao_slices_by_atom,
        real_atom_indices,
    )
    return projected_eigenvalue_gradient(projected, projected_gradient)


def build_projection_molecule(molecule, basis: Optional[Sequence] = None):
    """Build the ghost-atom molecule carrying the DeePaTB projection basis."""

    try:
        from pyscf import gto
    except ImportError as exc:  # pragma: no cover - depends on runtime environment
        raise RuntimeError("PySCF is required to build projection integrals") from exc

    projection_basis = load_projection_basis(basis)
    coordinates = molecule.atom_coords(unit="Angstrom")
    atoms = [
        ["X", coordinate]
        for coordinate, element in zip(coordinates, molecule.elements)
        if not element.startswith("X")
    ]
    projected_molecule = gto.Mole()
    projected_molecule.atom = atoms
    projected_molecule.basis = projection_basis
    projected_molecule.build(0, 0, unit="Angstrom")
    return projected_molecule


def prepare_projection_integrals(
    molecule,
    basis: Optional[Sequence] = None,
) -> Tuple[object, Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...], List[int]]:
    """Build overlap and first-derivative overlap shells with PySCF."""

    try:
        from pyscf import gto
    except ImportError as exc:  # pragma: no cover - depends on runtime environment
        raise RuntimeError("PySCF is required to build projection integrals") from exc

    projection_basis = load_projection_basis(basis)
    shell_sections = get_shell_sections(projection_basis)
    projected_molecule = build_projection_molecule(molecule, projection_basis)
    if projected_molecule.natm == 0:
        raise ValueError("the molecule has no real atoms to project")
    if projected_molecule.nao % projected_molecule.natm != 0:
        raise ValueError("projection AO count is not divisible by projection atom count")
    projection_count = projected_molecule.nao // projected_molecule.natm
    if sum(shell_sections) != projection_count:
        raise ValueError(
            f"projection basis produces {projection_count} values per atom, "
            f"but shell sections describe {sum(shell_sections)}"
        )

    overlap = gto.intor_cross("int1e_ovlp", molecule, projected_molecule).reshape(
        molecule.nao, projected_molecule.natm, projection_count
    )
    overlap_derivative = gto.intor_cross(
        "int1e_ipovlp", molecule, projected_molecule
    ).reshape(3, molecule.nao, projected_molecule.natm, projection_count)
    overlap_tensor = torch.from_numpy(overlap).double()
    derivative_tensor = torch.from_numpy(overlap_derivative).double()
    return (
        projected_molecule,
        tuple(torch.split(overlap_tensor, shell_sections, dim=-1)),
        tuple(torch.split(derivative_tensor, shell_sections, dim=-1)),
        shell_sections,
    )
