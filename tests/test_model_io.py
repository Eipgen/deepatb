import numpy as np
import pytest

from deepatb.model_io import element_constant_energy, normalize_checkpoint


def test_normalize_checkpoint_removes_false_legacy_layer_norm():
    checkpoint = {"init_args": {"input_dim": 108, "layer_norm": False}}
    normalized = normalize_checkpoint(checkpoint)
    assert normalized["init_args"] == {"input_dim": 108}
    # The loader must not mutate the object returned by torch.load.
    assert checkpoint["init_args"]["layer_norm"] is False


def test_normalize_checkpoint_rejects_required_layer_norm():
    with pytest.raises(ValueError, match="requires layer_norm"):
        normalize_checkpoint({"init_args": {"layer_norm": True}})


def test_element_constant_energy():
    class Model:
        def __init__(self):
            self.elem_dict = {1: 0.2, 8: -0.5}

    atoms = np.asarray(
        [[[8, 0, 0, 0], [1, 0, 0, 1], [1, 0, 1, 0]]], dtype=float
    )
    np.testing.assert_allclose(element_constant_energy(Model(), atoms), [[-0.1]])
