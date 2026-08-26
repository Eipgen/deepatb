"""Run one Amesp aTB calculation with deterministic DeePaTB output fields."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from .amesp import (
    AmespParseError,
    parse_cartesian_force,
    parse_density_matrix,
    parse_energy,
    read_lines,
)


@dataclass(frozen=True)
class AmespCalculation:
    """Fields required by a DeePaTB single-point evaluation."""

    energy: float
    density: np.ndarray
    force: Optional[np.ndarray]
    output_path: Path


def render_atb_input(
    symbols: Sequence[str],
    coordinates_angstrom: np.ndarray,
    *,
    method: str = "aTB",
    charge: int = 0,
    multiplicity: int = 1,
    force: bool = True,
) -> str:
    """Render an aTB-family input used by the DeePaTB data pipeline.

    The bundled Amesp accepts the historical ``aTB`` alias, while the current
    official build requires an explicit version such as ``aTB1`` or ``aTB2``.
    Keeping this choice explicit avoids silently changing the Hamiltonian when
    switching executables.
    """

    coordinates = np.asarray(coordinates_angstrom, dtype=float)
    if coordinates.shape != (len(symbols), 3):
        raise ValueError(
            f"coordinates must have shape {(len(symbols), 3)}; got {coordinates.shape}"
        )
    if not np.isfinite(coordinates).all():
        raise ValueError("coordinates contain non-finite values")
    if multiplicity <= 0:
        raise ValueError("multiplicity must be positive")
    normalized_method = method.strip()
    if normalized_method.lower() not in {"atb", "atb1", "atb2", "atbbh"}:
        raise ValueError(
            "method must be one of aTB, aTB1, aTB2, or aTBBH; "
            f"got {method!r}"
        )

    method_line = f"! {normalized_method} force" if force else f"! {normalized_method}"
    lines = [
        method_line,
        ">atb",
        "repeleself on",
        "end",
        ">ope",
        # out=2 is required for the AO density matrix consumed by DeePaTB.
        "out 2",
        "fden off",
        "end",
        f">xyz {charge} {multiplicity}",
    ]
    lines.extend(
        f"{symbol:<3s} {coordinate[0]: .16f} {coordinate[1]: .16f} {coordinate[2]: .16f}"
        for symbol, coordinate in zip(symbols, coordinates)
    )
    lines.append("end")
    return "\n".join(lines) + "\n"


def run_atb(
    symbols: Sequence[str],
    coordinates_angstrom: np.ndarray,
    workdir: Union[str, Path],
    *,
    executable: Union[str, Path] = "amesp",
    method: str = "aTB",
    charge: int = 0,
    multiplicity: int = 1,
    force: bool = True,
    stem: str = "deepatb",
) -> AmespCalculation:
    """Run Amesp and parse energy, density, and optional physical force.

    Amesp 2.1 checks that its executable directory is present in ``PATH`` even
    when invoked through an absolute path, so the runner prepends that directory
    explicitly.  Successful process exit alone is insufficient; required
    output markers and ``Normal termination`` are also checked.
    """

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    input_path = workdir / f"{stem}.aip"
    output_path = workdir / f"{stem}.aop"
    input_path.write_text(
        render_atb_input(
            symbols,
            coordinates_angstrom,
            method=method,
            charge=charge,
            multiplicity=multiplicity,
            force=force,
        ),
        encoding="utf-8",
    )

    executable_path = Path(executable).expanduser()
    command = str(executable_path.resolve()) if executable_path.exists() else str(executable)
    environment = os.environ.copy()
    if executable_path.exists():
        environment["PATH"] = (
            f"{executable_path.resolve().parent}{os.pathsep}{environment.get('PATH', '')}"
        )
    completed = subprocess.run(
        [command, input_path.name],
        cwd=workdir,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Amesp exited with status {completed.returncode}:\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    if not output_path.exists():
        raise RuntimeError(f"Amesp did not create {output_path}")

    contents = read_lines(output_path)
    if not any("Normal termination of Amesp!" in line for line in contents):
        tail = "".join(contents[-20:])
        raise AmespParseError(f"Amesp did not terminate normally in {output_path}:\n{tail}")
    parsed_force = (
        parse_cartesian_force(contents, len(symbols), source=output_path)
        if force
        else None
    )
    return AmespCalculation(
        energy=parse_energy(contents, source=output_path),
        density=parse_density_matrix(contents, source=output_path),
        force=parsed_force,
        output_path=output_path,
    )
