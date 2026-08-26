import torch

from deepatb.self_consistent import evaluate_density_correction


class SmoothDescriptorModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.tensor([0.3, -0.2], dtype=torch.float64)
        )

    def forward(self, descriptor):
        # A symmetric smooth function of each shell's eigenvalues avoids an
        # artificial eigenvector-order dependence in this potential test.
        atom_energy = (descriptor.square() * self.weight).sum(dim=-1)
        return atom_energy.sum(dim=-1, keepdim=True)


def test_density_correction_potential_matches_finite_difference():
    density = torch.tensor(
        [[0.8, 0.1, -0.1], [0.1, 0.6, 0.05], [-0.1, 0.05, 0.7]],
        dtype=torch.float64,
    )
    overlap = torch.tensor(
        [
            [[0.7, 0.1], [0.2, -0.1]],
            [[0.0, 0.6], [0.3, 0.4]],
            [[0.2, -0.2], [0.5, 0.2]],
        ],
        dtype=torch.float64,
    )
    perturbation = torch.tensor(
        [[0.2, -0.1, 0.03], [-0.1, 0.05, 0.04], [0.03, 0.04, -0.08]],
        dtype=torch.float64,
    )
    model = SmoothDescriptorModel()
    correction = evaluate_density_correction(model, density, [overlap])

    epsilon = 1.0e-6
    energy_plus = evaluate_density_correction(
        model, density + epsilon * perturbation, [overlap]
    ).energy
    energy_minus = evaluate_density_correction(
        model, density - epsilon * perturbation, [overlap]
    ).energy
    finite_difference = (energy_plus - energy_minus) / (2.0 * epsilon)
    analytic = torch.sum(correction.potential * perturbation)
    torch.testing.assert_close(
        analytic, finite_difference.squeeze(), atol=2e-9, rtol=2e-8
    )
    torch.testing.assert_close(
        correction.potential,
        correction.potential.T,
        atol=1e-14,
        rtol=1e-14,
    )
