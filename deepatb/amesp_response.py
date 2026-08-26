"""Experimental post-SCF ML response through Amesp's internal CPSCC solver.

The official Amesp executable published on 2026-08-23 contains the aTB
response and gradient implementation, but exposes no supported external API.
For that exact binary this module uses GDB to stop immediately after TDA-aTB
has assembled its response matrices, adds the DeePaTB one-particle potential,
and lets Amesp finish its existing analytic-gradient path.

This is deliberately version locked.  Instruction addresses and stack-frame
offsets are implementation details, so an unknown executable is rejected
before it is run.  The returned term is the density-response contribution for
the post-SCF DeePaTB energy model; the explicit projection/Pulay term remains
the responsibility of :mod:`deepatb.descriptor` and :mod:`deepatb.force`.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from .amesp import AmespParseError, parse_cartesian_force, read_lines
from .amesp_runner import render_atb_input


@dataclass(frozen=True)
class AmespResponseProfile:
    """Version-specific locations needed to inject the aTB response matrices."""

    sha256: str
    description: str
    breakpoint_after_preparation: int
    nocc_address: int
    restricted_mo_descriptor_address: int
    atbctda_address: int
    w_pointer_rbp_offset: int


@dataclass(frozen=True)
class AmespResponseResult:
    """Amesp forces whose difference isolates the injected ML response."""

    response_force: np.ndarray
    baseline_tda_force: np.ndarray
    injected_tda_force: np.ndarray
    baseline_output: Path
    injected_output: Path


OFFICIAL_AMESP_2026_08_23 = AmespResponseProfile(
    sha256="4e8656ab04c11914f65e2dd24177b9c1834012d6f2f176453f41d3f48aad58d6",
    description="official Amesp 2.1(dev) download dated 2026-08-23",
    # Restricted TDA-aTB gradient: instruction immediately after
    # pre_tda_atb_cpscc_close_ returns and before cpscf_close_ is called.
    breakpoint_after_preparation=0xAEE619,
    nocc_address=0x2C5C1D8,
    restricted_mo_descriptor_address=0x2659E00,
    atbctda_address=0x2C86A88,
    # tda_atb_d1_close_ keeps the W(2) matrix pointer at RBP-0x160.
    w_pointer_rbp_offset=0x160,
)

_PROFILES = {OFFICIAL_AMESP_2026_08_23.sha256: OFFICIAL_AMESP_2026_08_23}


def executable_sha256(path: Union[str, Path]) -> str:
    """Return the SHA-256 digest of an executable without loading it in memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_response_profile(path: Union[str, Path]) -> AmespResponseProfile:
    """Return the matching binary profile or fail before unsafe injection."""

    executable = Path(path).expanduser().resolve()
    digest = executable_sha256(executable)
    try:
        return _PROFILES[digest]
    except KeyError as exc:
        supported = ", ".join(sorted(_PROFILES))
        raise RuntimeError(
            f"unsupported Amesp executable SHA-256 {digest}; supported: {supported}. "
            "Response injection is address-sensitive and cannot guess a profile."
        ) from exc


def render_tda_response_input(
    symbols: Sequence[str],
    coordinates_angstrom: np.ndarray,
    *,
    method: str = "aTB1",
    charge: int = 0,
    multiplicity: int = 1,
) -> str:
    """Render the one-state TDA-aTB gradient used as a response carrier."""

    if multiplicity != 1:
        raise ValueError(
            "the current response profile supports only restricted closed-shell systems"
        )
    text = render_atb_input(
        symbols,
        coordinates_angstrom,
        method=method,
        charge=charge,
        multiplicity=multiplicity,
        force=True,
    )
    lines = text.splitlines()
    lines[0] = lines[0].replace(f"! {method}", f"! {method} tda", 1)
    xyz_marker = f">xyz {charge} {multiplicity}"
    try:
        xyz_index = lines.index(xyz_marker)
    except ValueError as exc:  # pragma: no cover - guarded by render_atb_input
        raise RuntimeError(f"rendered Amesp input lacks {xyz_marker!r}") from exc
    lines[xyz_index:xyz_index] = [
        ">posthf",
        "nstates 1",
        "root 1",
        "end",
    ]
    return "\n".join(lines) + "\n"


def _checked_force(path: Path, atom_count: int) -> np.ndarray:
    contents = read_lines(path)
    if not any("Normal termination of Amesp!" in line for line in contents):
        tail = "".join(contents[-20:])
        raise AmespParseError(f"Amesp response calculation failed in {path}:\n{tail}")
    return parse_cartesian_force(contents, atom_count, source=path)


def _run_process(
    command: Sequence[str],
    *,
    workdir: Path,
    environment: dict,
    description: str,
) -> None:
    completed = subprocess.run(
        list(command),
        cwd=workdir,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{description} exited with status {completed.returncode}:\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )


def _gdb_injection_script(
    profile: AmespResponseProfile,
    *,
    input_name: str,
    potential_path: Path,
    ao_count: int,
) -> str:
    """Build the version-locked GDB commands executed inside Amesp."""

    # GDB's embedded Python normally has only the standard library.  The
    # matrix transformation is therefore written with Python lists instead of
    # NumPy.  C is stored in Fortran order, while the raw potential is row-major.
    python_lines = [
        "import gdb, math, struct",
        "inferior = gdb.selected_inferior()",
        f"expected_n = {ao_count}",
        "n = int(gdb.parse_and_eval('$r13'))",
        "if n != expected_n:",
        "    raise gdb.GdbError(f'AO count mismatch: Amesp={n}, potential={expected_n}')",
        f"nocc = struct.unpack('<i', inferior.read_memory({profile.nocc_address}, 4).tobytes())[0]",
        "if not 0 < nocc < n:",
        "    raise gdb.GdbError(f'invalid restricted occupation count {nocc} for {n} AOs')",
        f"mo_address = struct.unpack('<Q', inferior.read_memory({profile.restricted_mo_descriptor_address}, 8).tobytes())[0]",
        "coefficients = struct.unpack('<' + 'd' * (n*n), inferior.read_memory(mo_address, n*n*8).tobytes())",
        f"potential_raw = open({str(potential_path)!r}, 'rb').read()",
        "if len(potential_raw) != n*n*8:",
        "    raise gdb.GdbError(f'potential byte count {len(potential_raw)} != {n*n*8}')",
        "potential = struct.unpack('<' + 'd' * (n*n), potential_raw)",
        "temporary = [[sum(potential[i*n+k] * coefficients[k+j*n] for k in range(n)) for j in range(n)] for i in range(n)]",
        "potential_mo = [[sum(coefficients[k+i*n] * temporary[k][j] for k in range(n)) for j in range(n)] for i in range(n)]",
        f"atbctda = struct.unpack('<d', inferior.read_memory({profile.atbctda_address}, 8).tobytes())[0]",
        "if not math.isfinite(atbctda) or abs(atbctda) < 1.0e-14:",
        "    raise gdb.GdbError(f'invalid atbctda scale {atbctda}')",
        "scale = 1.0 / atbctda",
        "rbp = int(gdb.parse_and_eval('$rbp'))",
        f"w_address = struct.unpack('<Q', inferior.read_memory(rbp-{profile.w_pointer_rbp_offset}, 8).tobytes())[0]",
        "w_matrix = list(struct.unpack('<' + 'd' * (n*n), inferior.read_memory(w_address, n*n*8).tobytes()))",
        "for i in range(nocc):",
        "    for j in range(nocc):",
        "        w_matrix[i+j*n] += scale * potential_mo[i][j]",
        "inferior.write_memory(w_address, struct.pack('<' + 'd' * (n*n), *w_matrix))",
        "l_address = int(gdb.parse_and_eval('$r15'))",
        "l_matrix = list(struct.unpack('<' + 'd' * (n*n), inferior.read_memory(l_address, n*n*8).tobytes()))",
        "for i in range(nocc):",
        "    for a in range(nocc, n):",
        "        l_matrix[i+a*n] += scale * potential_mo[i][a]",
        "        l_matrix[a+i*n] += scale * potential_mo[a][i]",
        "inferior.write_memory(l_address, struct.pack('<' + 'd' * (n*n), *l_matrix))",
    ]
    return "\n".join(
        [
            "set pagination off",
            "set confirm off",
            f"break *0x{profile.breakpoint_after_preparation:x}",
            f"run {input_name}",
            "python",
            *python_lines,
            "end",
            "continue",
            "quit",
            "",
        ]
    )


def run_post_scf_response(
    symbols: Sequence[str],
    coordinates_angstrom: np.ndarray,
    potential_ao: np.ndarray,
    workdir: Union[str, Path],
    *,
    executable: Union[str, Path],
    method: str = "aTB1",
    charge: int = 0,
    multiplicity: int = 1,
    stem: str = "deepatb_response",
    gdb_executable: Optional[Union[str, Path]] = None,
) -> AmespResponseResult:
    """Return the post-SCF ML density-response force from versioned Amesp.

    Two otherwise identical TDA-aTB gradients are evaluated.  Their
    difference removes every excited-state term and retains only the linear
    response caused by the injected DeePaTB potential.  The TDA carrier scales
    both W and L by ``atbctda`` later in the gradient path, so the injected
    matrices are divided by Amesp's live value of that parameter.
    """

    executable_path = Path(executable).expanduser().resolve()
    profile = select_response_profile(executable_path)
    if method.lower() != "atb1":
        raise ValueError(
            "the validated response profile currently supports method='aTB1' only"
        )
    if multiplicity != 1:
        raise ValueError("the validated response profile supports closed shells only")
    gdb_path = str(gdb_executable or shutil.which("gdb") or "")
    if not gdb_path:
        raise RuntimeError("GDB is required for the experimental Amesp response path")

    potential = np.asarray(potential_ao, dtype=float)
    if potential.ndim != 2 or potential.shape[0] != potential.shape[1]:
        raise ValueError(f"potential_ao must be square; got {potential.shape}")
    if not np.isfinite(potential).all():
        raise ValueError("potential_ao contains non-finite values")
    if not np.allclose(potential, potential.T, atol=1.0e-10, rtol=1.0e-10):
        raise ValueError("potential_ao must be symmetric")

    workdir_path = Path(workdir)
    workdir_path.mkdir(parents=True, exist_ok=True)
    input_text = render_tda_response_input(
        symbols,
        coordinates_angstrom,
        method=method,
        charge=charge,
        multiplicity=multiplicity,
    )
    baseline_input = workdir_path / f"{stem}_baseline.aip"
    injected_input = workdir_path / f"{stem}_injected.aip"
    baseline_input.write_text(input_text, encoding="utf-8")
    injected_input.write_text(input_text, encoding="utf-8")
    baseline_output = baseline_input.with_suffix(".aop")
    injected_output = injected_input.with_suffix(".aop")

    environment = os.environ.copy()
    environment["PATH"] = (
        f"{executable_path.parent}{os.pathsep}{environment.get('PATH', '')}"
    )
    _run_process(
        [str(executable_path), baseline_input.name],
        workdir=workdir_path,
        environment=environment,
        description="baseline TDA-aTB response carrier",
    )
    baseline_force = _checked_force(baseline_output, len(symbols))

    potential_path = workdir_path / f"{stem}_potential.bin"
    np.asarray(potential, dtype="<f8", order="C").tofile(potential_path)
    gdb_script = workdir_path / f"{stem}_inject.gdb"
    gdb_script.write_text(
        _gdb_injection_script(
            profile,
            input_name=injected_input.name,
            potential_path=potential_path,
            ao_count=potential.shape[0],
        ),
        encoding="utf-8",
    )
    _run_process(
        [
            gdb_path,
            "--quiet",
            "--batch",
            f"--command={gdb_script}",
            "--args",
            str(executable_path),
            injected_input.name,
        ],
        workdir=workdir_path,
        environment=environment,
        description="GDB-injected TDA-aTB response carrier",
    )
    injected_force = _checked_force(injected_output, len(symbols))
    return AmespResponseResult(
        response_force=injected_force - baseline_force,
        baseline_tda_force=baseline_force,
        injected_tda_force=injected_force,
        baseline_output=baseline_output,
        injected_output=injected_output,
    )
