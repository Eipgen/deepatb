import os
from pathlib import Path

import numpy as np
import pytest

from deepatb.amesp_response import (
    OFFICIAL_AMESP_2026_08_23,
    render_tda_response_input,
    run_post_scf_response,
    select_response_profile,
)
from deepatb.amesp_runner import run_atb
from deepatb.constants import BOHR_TO_ANGSTROM


def test_render_tda_response_input_keeps_atb_settings_and_adds_posthf():
    text = render_tda_response_input(
        ["H", "H"],
        np.asarray([[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]]),
    )
    assert text.startswith("! aTB1 tda force\n")
    assert ">atb\nrepeleself on\nend\n" in text
    assert ">posthf\nnstates 1\nroot 1\nend\n>xyz 0 1\n" in text


def test_render_tda_response_input_rejects_open_shell():
    with pytest.raises(ValueError, match="closed-shell"):
        render_tda_response_input(
            ["H"], np.zeros((1, 3)), charge=0, multiplicity=2
        )


def test_select_response_profile_rejects_unknown_binary(tmp_path: Path):
    executable = tmp_path / "amesp"
    executable.write_bytes(b"not the profiled Amesp binary")
    with pytest.raises(RuntimeError, match="unsupported Amesp executable"):
        select_response_profile(executable)


def test_official_profile_records_expected_release():
    assert OFFICIAL_AMESP_2026_08_23.breakpoint_after_preparation == 0xAEE619
    assert len(OFFICIAL_AMESP_2026_08_23.sha256) == 64


def test_official_amesp_response_matches_density_finite_difference(tmp_path: Path):
    executable = os.environ.get("DEEPATB_OFFICIAL_AMESP")
    if not executable:
        pytest.skip("set DEEPATB_OFFICIAL_AMESP to run the binary response test")

    symbols = ["O", "H", "H"]
    coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.758602, 0.0, 0.504284],
            [-0.758602, 0.0, 0.504284],
        ]
    )
    # A C2v-symmetric one-particle potential exercises s/p mixing while
    # retaining exact molecular symmetry in the expected response force.
    potential = np.asarray(
        [
            [0.03601447, 0.0, 0.0, 0.00575603, 0.05394669, 0.05394669],
            [0.0, 0.01098017, 0.0, 0.0, 0.01117905, -0.01117905],
            [0.0, 0.0, 0.00749865, 0.0, 0.0, 0.0],
            [0.00575603, 0.0, 0.0, -0.00049989, 0.01197669, 0.01197669],
            [0.05394669, 0.01117905, 0.0, 0.01197669, 0.05001955, 0.04036770],
            [0.05394669, -0.01117905, 0.0, 0.01197669, 0.04036770, 0.05001955],
        ]
    )
    response = run_post_scf_response(
        symbols,
        coordinates,
        potential,
        tmp_path / "response",
        executable=executable,
        method="aTB1",
    ).response_force

    displacement_bohr = 1.0e-3
    displacement_angstrom = displacement_bohr * BOHR_TO_ANGSTROM
    density_response = np.zeros_like(coordinates)
    for atom in range(len(symbols)):
        for axis in range(3):
            plus = coordinates.copy()
            minus = coordinates.copy()
            plus[atom, axis] += displacement_angstrom
            minus[atom, axis] -= displacement_angstrom
            plus_density = run_atb(
                symbols,
                plus,
                tmp_path / f"plus_{atom}_{axis}",
                executable=executable,
                method="aTB1",
                force=False,
            ).density
            minus_density = run_atb(
                symbols,
                minus,
                tmp_path / f"minus_{atom}_{axis}",
                executable=executable,
                method="aTB1",
                force=False,
            ).density
            density_derivative = (plus_density - minus_density) / (
                2.0 * displacement_bohr
            )
            density_response[atom, axis] = -np.sum(potential * density_derivative)

    np.testing.assert_allclose(response, density_response, atol=3.0e-5, rtol=0.0)
