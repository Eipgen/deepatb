"""Tests for preparation scripts, bundled adapters, and training configs."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from deepatb.constants import BOHR_TO_ANGSTROM, HARTREE_TO_KCAL_PER_MOL

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, relative_path: str):
    path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gamesp_element_table_has_tc_and_unique_symbols():
    gamesp = _load_module("gamesp_adapter", "Amesp/Bin/gamesp.py")
    symbols = [entry.strip() for entry in gamesp.ELEMENTS]
    assert symbols[43] == "Tc"
    assert symbols[52] == "Te"
    assert len(symbols) == len(set(symbols))


def test_xyztoatomnpy_handles_nested_dirs_and_trailing_slashes(tmp_path):
    script = _load_module("xyztoatomnpy_script", "job/01_prepare/02_xyztoatomnpy.py")
    xyz_dir = tmp_path / "nested" / "sub"
    xyz_dir.mkdir(parents=True)
    xyz_file = xyz_dir / "water.xyz"
    xyz_file.write_text(
        "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.586\nH 0.0 -0.757 0.586\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "npydata"
    script.main(["--dir", f"{xyz_dir}/", "--output-dir", str(out_dir)])

    saved = np.load(out_dir / "water" / "atom.npy")
    assert saved.shape == (1, 3, 4)
    np.testing.assert_allclose(saved[0, :, 0], [8.0, 1.0, 1.0])
    np.testing.assert_allclose(
        saved[0, 1, 1:],
        [0.0, 0.757 / BOHR_TO_ANGSTROM, 0.586 / BOHR_TO_ANGSTROM],
    )


def test_get_delta_energy_uses_canonical_hartree_conversion(tmp_path):
    script = _load_module("delta_energy_script", "job/01_prepare/04_get_delta_energy.py")
    table = tmp_path / "energies.txt"
    ref_kcal = -25356.413934392192
    base_ha = -41.3616144671
    table.write_text(f"0001__test.xyz {ref_kcal} {base_ha}\n", encoding="utf-8")
    out_dir = tmp_path / "npydata"
    script.main(["--input", str(table), "--output-dir", str(out_dir)])

    expected_ref = ref_kcal / HARTREE_TO_KCAL_PER_MOL
    expected_delta = expected_ref - base_ha
    assert np.load(out_dir / "0001__test" / "e_tot.npy")[0] == pytest.approx(expected_ref)
    assert np.load(out_dir / "0001__test" / "e_base.npy")[0] == pytest.approx(base_ha)
    assert np.load(out_dir / "0001__test" / "l_e_delta.npy")[0, 0] == pytest.approx(expected_delta)


def test_energy_only_training_config_disables_force_loss():
    from ruamel.yaml import YAML

    config_path = REPO_ROOT / "job/02_train/train_energy_input.yaml"
    data = YAML(typ="safe").load(config_path.read_text(encoding="utf-8"))
    assert data["data_args"]["extra_label"] is False
    assert data["train_args"]["force_factor"] == 0.0
    assert data["train_args"]["n_epoch"] == 30000
