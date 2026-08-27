import numpy as np

from deepatb.finite_difference import central_difference_force


def test_central_difference_force_for_quadratic_energy():
    coordinates = np.asarray([[0.1, -0.2, 0.3], [0.4, 0.0, -0.5]])

    def energy(value):
        return 0.5 * np.square(value).sum()

    reference, force = central_difference_force(
        coordinates, energy, displacement=1.0e-5
    )
    assert reference == 0.5 * np.square(coordinates).sum()
    np.testing.assert_allclose(force, -coordinates, atol=1e-11)
