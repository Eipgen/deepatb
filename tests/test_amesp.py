import numpy as np
import pytest

from deepatb.amesp import (
    AmespParseError,
    parse_cartesian_force,
    parse_density_matrix,
    parse_energy,
)


def test_parse_energy_returns_last_completed_value():
    contents = [
        " Final Energy                 -1.000000000000D+00\n",
        " intermediate output\n",
        " Final Energy                 -1.250000000000E+00\n",
    ]
    assert parse_energy(contents) == pytest.approx(-1.25)


def test_parse_energy_rejects_missing_marker():
    with pytest.raises(AmespParseError, match="Final Energy not found"):
        parse_energy(["calculation failed\n"])


def test_parse_cartesian_force_handles_headers_symbols_and_fortran_exponents():
    contents = [
        " Cartesian Force\n",
        " Atom             X             Y             Z\n",
        " 1 C       1.0D-02    -2.0D-02     3.0D-02\n",
        " 2 H      -4.0E-02     5.0E-02    -6.0E-02\n",
    ]
    force = parse_cartesian_force(contents, 2)
    np.testing.assert_allclose(
        force,
        [[0.01, -0.02, 0.03], [-0.04, 0.05, -0.06]],
    )


def test_parse_cartesian_force_handles_actual_amesp_symbol_rows():
    contents = [
        " Cartesian Force (Hartrees/Bohr):\n",
        "                    x                y                z\n",
        "  H           0.0000000000     0.0000000000    -0.0494896198\n",
        "  H           0.0000000000     0.0000000000     0.0494896198\n",
        "\n",
    ]
    force = parse_cartesian_force(contents, 2)
    np.testing.assert_allclose(
        force,
        [[0.0, 0.0, -0.0494896198], [0.0, 0.0, 0.0494896198]],
    )


def test_parse_cartesian_force_rejects_incomplete_table():
    with pytest.raises(AmespParseError, match="no complete"):
        parse_cartesian_force([" Cartesian Force\n", " 1 0 0 0\n"], 2)


def test_parse_blocked_density_matrix():
    contents = [
        " Density Matrix:\n",
        "             1             2\n",
        " 1   1.000000D+00\n",
        " 2   2.000000D-01   9.000000D-01\n",
        " 3   3.000000D-01   4.000000D-01\n",
        "             3\n",
        " 3   8.000000D-01\n",
        " Full Mulliken population analysis:\n",
    ]
    matrix = parse_density_matrix(contents)
    np.testing.assert_allclose(
        matrix,
        [[1.0, 0.2, 0.3], [0.2, 0.9, 0.4], [0.3, 0.4, 0.8]],
    )


def test_parse_density_matrix_requires_complete_diagonal():
    contents = [
        " Density Matrix:\n",
        " 1 2\n",
        " 1 1.0\n",
        " 2 0.1\n",
        " Full Mulliken population analysis:\n",
    ]
    with pytest.raises(AmespParseError, match="missing diagonal"):
        parse_density_matrix(contents)
