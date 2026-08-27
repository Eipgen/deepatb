from pathlib import Path

import numpy as np
import pytest
import torch

from deepatb.constants import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from deepatb.force import compute_force_correction, convert_force, save_force_labels


class QuadraticModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.5, dtype=torch.float64))

    def forward(self, descriptor):
        return self.scale * descriptor.square().sum(dim=(-2, -1), keepdim=False).unsqueeze(-1)


def test_force_unit_conversion():
    force = np.asarray([[1.0, -2.0, 3.0]])
    converted = convert_force(force, "eV/Ang", "hartree/bohr")
    np.testing.assert_allclose(
        converted, force * BOHR_TO_ANGSTROM / HARTREE_TO_EV
    )
    np.testing.assert_allclose(
        convert_force(converted, "hartree/bohr", "eV/angstrom"), force
    )


def test_save_force_labels(tmp_path: Path):
    reference = np.asarray([[0.3, 0.2, 0.1]])
    base = np.asarray([[0.1, 0.1, 0.1]])
    outputs = save_force_labels(tmp_path, reference, base)
    assert set(outputs) == {"f_ref", "f_base", "l_f_delta"}
    np.testing.assert_allclose(np.load(tmp_path / "l_f_delta.npy"), [[[0.2, 0.1, 0.0]]])


def test_force_contraction_and_force_training_gradient():
    model = QuadraticModel()
    descriptor = torch.tensor(
        [[[0.2, -0.1], [0.4, 0.3]]], dtype=torch.float64
    )
    generator = torch.Generator().manual_seed(4)
    grad_vx = torch.randn(
        1, 2, 3, 2, 2, generator=generator, dtype=torch.float64
    )

    energy, force = compute_force_correction(
        model, descriptor, grad_vx, create_graph=True
    )
    expected_gradient = 2.0 * model.scale.detach() * descriptor
    expected_force = -torch.einsum(
        "...bxap,...ap->...bx", grad_vx, expected_gradient
    )
    torch.testing.assert_close(force, expected_force)

    loss = energy.square().mean() + force.square().mean()
    loss.backward()
    assert model.scale.grad is not None
    assert torch.isfinite(model.scale.grad)
    assert model.scale.grad.abs() > 0


def test_force_contraction_validates_gradient_shape():
    model = QuadraticModel()
    with pytest.raises(ValueError, match="grad_vx"):
        compute_force_correction(
            model,
            np.zeros((1, 2, 3)),
            np.zeros((1, 2, 3, 2, 4)),
        )
