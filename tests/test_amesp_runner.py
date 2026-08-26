from pathlib import Path

import numpy as np
import pytest

from deepatb.amesp_runner import render_atb_input, run_atb


def test_render_atb_input_requests_density_and_force():
    text = render_atb_input(["H"], np.zeros((1, 3)), force=True)
    assert text.startswith("! aTB force\n")
    assert "out 2" in text
    assert ">xyz 0 1" in text


def test_render_atb_input_accepts_explicit_official_atb_version():
    text = render_atb_input(
        ["H"], np.zeros((1, 3)), method="aTB1", force=False
    )
    assert text.startswith("! aTB1\n")


def test_bundled_amesp_single_point(tmp_path: Path):
    executable = Path(__file__).resolve().parents[1] / "Amesp" / "Bin" / "amesp"
    if not executable.exists() or not executable.stat().st_mode & 0o111:
        pytest.skip("bundled Amesp executable is unavailable on this platform")

    result = run_atb(
        ["H", "H"],
        np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]]),
        tmp_path,
        executable=executable,
        force=True,
    )
    assert result.energy == pytest.approx(-1.9825609681)
    assert result.density.shape == (2, 2)
    assert result.force.shape == (2, 3)
    np.testing.assert_allclose(result.force.sum(axis=0), 0.0, atol=1e-12)
