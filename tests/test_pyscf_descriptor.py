import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import gto

from deepatb.basis import build_atb_orbital_basis
from deepatb.descriptor import (
    make_eigenvalue_descriptor,
    make_eigenvalue_gradient,
    prepare_projection_integrals,
)


def test_pyscf_projection_integral_gradient_matches_geometry_difference():
    """Verify signs and Bohr units against real PySCF derivative integrals."""

    molecule = gto.M(
        atom="H 0 0 -0.35; H 0 0 0.35",
        basis=build_atb_orbital_basis(["H"]),
        unit="Angstrom",
        verbose=0,
    )
    generator = np.random.default_rng(2026)
    raw_density = generator.normal(size=(molecule.nao, molecule.nao))
    density = raw_density + raw_density.T

    _, overlap, overlap_derivative, _ = prepare_projection_integrals(molecule)
    analytic = make_eigenvalue_gradient(
        density,
        overlap,
        overlap_derivative,
        molecule.aoslice_by_atom(),
    ).detach().numpy()

    coordinates = molecule.atom_coords(unit="Bohr")
    displacement = 1.0e-5
    finite_difference = np.zeros_like(analytic)
    for atom in range(molecule.natm):
        for component in range(3):
            plus = coordinates.copy()
            minus = coordinates.copy()
            plus[atom, component] += displacement
            minus[atom, component] -= displacement
            molecule_plus = molecule.set_geom_(plus, unit="Bohr", inplace=False)
            molecule_minus = molecule.set_geom_(minus, unit="Bohr", inplace=False)
            _, overlap_plus, _, _ = prepare_projection_integrals(molecule_plus)
            _, overlap_minus, _, _ = prepare_projection_integrals(molecule_minus)
            descriptor_plus = make_eigenvalue_descriptor(
                density, overlap_plus
            ).detach().numpy()
            descriptor_minus = make_eigenvalue_descriptor(
                density, overlap_minus
            ).detach().numpy()
            finite_difference[atom, component] = (
                descriptor_plus - descriptor_minus
            ) / (2.0 * displacement)

    np.testing.assert_allclose(analytic, finite_difference, atol=2e-8, rtol=2e-7)
    np.testing.assert_allclose(analytic.sum(axis=0), 0.0, atol=1e-12)
