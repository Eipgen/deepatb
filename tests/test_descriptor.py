import numpy as np
import torch

from deepatb.descriptor import (
    get_shell_sections,
    make_eigenvalue_descriptor,
    make_projected_density_gradient,
    projected_eigenvalue_gradient,
)


def test_default_projection_basis_has_108_values_per_atom():
    assert sum(get_shell_sections()) == 108


def test_descriptor_shape_with_batch_dimensions():
    density = torch.eye(4, dtype=torch.float64).repeat(3, 1, 1)
    overlap = torch.arange(24, dtype=torch.float64).reshape(4, 2, 3) / 20.0
    descriptor = make_eigenvalue_descriptor(density, [overlap])
    assert descriptor.shape == (3, 2, 3)


def test_projected_density_gradient_is_translation_invariant():
    generator = torch.Generator().manual_seed(7)
    raw_density = torch.randn(4, 4, generator=generator, dtype=torch.float64)
    density = raw_density + raw_density.T
    overlap = torch.randn(4, 2, 2, generator=generator, dtype=torch.float64)
    derivative = torch.randn(
        3, 4, 2, 2, generator=generator, dtype=torch.float64
    )
    ao_slices = np.asarray([[0, 0, 0, 2], [0, 0, 2, 4]])

    (gradient,) = make_projected_density_gradient(
        density, [overlap], [derivative], ao_slices
    )
    torch.testing.assert_close(
        gradient.sum(dim=0), torch.zeros_like(gradient.sum(dim=0)), atol=1e-12, rtol=1e-12
    )


def test_eigenvalue_gradient_matches_matrix_finite_difference():
    projected = torch.tensor(
        [
            [[1.0, 0.1], [0.1, 2.0]],
            [[0.7, -0.2], [-0.2, 1.6]],
        ],
        dtype=torch.float64,
    )
    generator = torch.Generator().manual_seed(11)
    raw_gradient = torch.randn(
        2, 3, 2, 2, 2, generator=generator, dtype=torch.float64
    )
    gradient = 0.5 * (raw_gradient + raw_gradient.transpose(-1, -2))
    analytic = projected_eigenvalue_gradient([projected], [gradient])

    displacement = 1.0e-6
    finite_difference = torch.empty_like(analytic)
    for atom in range(2):
        for component in range(3):
            plus = torch.linalg.eigvalsh(
                projected + displacement * gradient[atom, component]
            )
            minus = torch.linalg.eigvalsh(
                projected - displacement * gradient[atom, component]
            )
            finite_difference[atom, component] = (
                plus - minus
            ) / (2.0 * displacement)

    torch.testing.assert_close(analytic, finite_difference, atol=2e-9, rtol=2e-8)
