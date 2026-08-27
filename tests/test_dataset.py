from pathlib import Path

import numpy as np
import pytest

from deepatb.dataset import ForceDatasetShape, validate_force_dataset


def make_dataset(path: Path):
    frames, atoms, raw_atoms, descriptors = 2, 3, 3, 5
    np.save(path / "dm_eig.npy", np.zeros((frames, atoms, descriptors)))
    np.save(path / "atom.npy", np.zeros((frames, atoms, 4)))
    np.save(path / "l_e_delta.npy", np.zeros((frames, 1)))
    np.save(path / "l_f_delta.npy", np.zeros((frames, raw_atoms, 3)))
    np.save(
        path / "grad_vx.npy",
        np.zeros((frames, raw_atoms, 3, atoms, descriptors)),
    )
    np.savetxt(
        path / "system.raw", [[atoms, raw_atoms, 7, descriptors]], fmt="%d"
    )


def test_validate_force_dataset(tmp_path: Path):
    make_dataset(tmp_path)
    assert validate_force_dataset(tmp_path) == ForceDatasetShape(2, 3, 3, 5)


def test_validate_force_dataset_rejects_missing_force(tmp_path: Path):
    make_dataset(tmp_path)
    (tmp_path / "l_f_delta.npy").unlink()
    with pytest.raises(FileNotFoundError, match="l_f_delta"):
        validate_force_dataset(tmp_path)


def test_validate_force_dataset_rejects_gradient_shape(tmp_path: Path):
    make_dataset(tmp_path)
    np.save(tmp_path / "grad_vx.npy", np.zeros((2, 3, 3, 3, 4)))
    with pytest.raises(ValueError, match="grad_vx"):
        validate_force_dataset(tmp_path)
