"""Central finite-difference utilities used to validate analytic forces."""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np

EnergyFunction = Callable[[np.ndarray], float]


def central_difference_force(
    coordinates: np.ndarray,
    energy_function: EnergyFunction,
    displacement: float = 1.0e-4,
) -> Tuple[float, np.ndarray]:
    """Evaluate energy and force by independent Cartesian central differences.

    Coordinates and displacement must use the same length unit.  The returned
    force uses the energy unit returned by ``energy_function`` divided by that
    length unit.
    """

    coordinates = np.asarray(coordinates, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(
            f"coordinates must have shape (natom, 3); got {coordinates.shape}"
        )
    if not np.isfinite(coordinates).all():
        raise ValueError("coordinates contain non-finite values")
    if displacement <= 0:
        raise ValueError("displacement must be positive")

    reference_energy = float(energy_function(coordinates.copy()))
    if not np.isfinite(reference_energy):
        raise ValueError("energy_function returned a non-finite reference energy")

    force = np.empty_like(coordinates)
    for atom_index in range(coordinates.shape[0]):
        for component in range(3):
            plus = coordinates.copy()
            minus = coordinates.copy()
            plus[atom_index, component] += displacement
            minus[atom_index, component] -= displacement
            energy_plus = float(energy_function(plus))
            energy_minus = float(energy_function(minus))
            if not np.isfinite(energy_plus) or not np.isfinite(energy_minus):
                raise ValueError(
                    f"energy_function returned a non-finite displaced energy "
                    f"for atom {atom_index}, component {component}"
                )
            force[atom_index, component] = -(
                energy_plus - energy_minus
            ) / (2.0 * displacement)
    return reference_energy, force
