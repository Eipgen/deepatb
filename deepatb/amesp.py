"""Strict parsers for the Amesp text fields consumed by DeePaTB.

The original scripts returned zero-valued energies or forces when a marker was
missing.  That behavior can silently turn failed calculations into training
labels, so these helpers fail loudly and include the source path in errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np


class AmespParseError(ValueError):
    """Raised when a required Amesp output field is absent or malformed."""


@dataclass(frozen=True)
class AmespResult:
    """Energy and optional Cartesian force parsed from one Amesp output."""

    energy: float
    force: Optional[np.ndarray] = None


def _source_suffix(source: Optional[Union[str, Path]]) -> str:
    return "" if source is None else f" in {source}"


def _as_float(token: str) -> float:
    """Parse ordinary and Fortran-style scientific notation."""

    return float(token.replace("D", "E").replace("d", "e"))


def read_lines(path: Union[str, Path]) -> list[str]:
    """Read an Amesp output file without discarding table indentation."""

    with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
        return handle.readlines()


def parse_energy(
    contents: Sequence[str], *, source: Optional[Union[str, Path]] = None
) -> float:
    """Return the last ``Final Energy`` value from Amesp output.

    Choosing the last occurrence also handles optimization-style outputs that
    contain more than one completed electronic-structure calculation.
    """

    values: list[float] = []
    for line in contents:
        if not line.lstrip().startswith("Final Energy"):
            continue
        try:
            values.append(_as_float(line.split()[-1]))
        except (IndexError, ValueError) as exc:
            raise AmespParseError(
                f"malformed Final Energy line{_source_suffix(source)}: {line.rstrip()}"
            ) from exc
    if not values:
        raise AmespParseError(f"Final Energy not found{_source_suffix(source)}")
    return values[-1]


def _force_row(line: str) -> Optional[tuple[Optional[int], list[float]]]:
    tokens = line.split()
    if len(tokens) < 4:
        return None
    try:
        atom_index = int(tokens[0])
    except ValueError:
        atom_index = None

    numeric_tail: list[float] = []
    for token in tokens[1:]:
        try:
            numeric_tail.append(_as_float(token))
        except ValueError:
            # Amesp variants may include an element symbol after the index.
            continue
    if len(numeric_tail) < 3:
        return None
    return atom_index, numeric_tail[-3:]


def parse_cartesian_force(
    contents: Sequence[str],
    num_atoms: int,
    *,
    source: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Return the last complete Amesp ``Cartesian Force`` table.

    The returned sign is exactly the sign printed by Amesp.  Conversion from a
    physical force to an external-program gradient belongs at the interface
    boundary and must not be hidden inside this parser.
    """

    if num_atoms <= 0:
        raise ValueError("num_atoms must be positive")

    marker_indices = [
        index
        for index, line in enumerate(contents)
        if line.lstrip().startswith("Cartesian Force")
    ]
    if not marker_indices:
        raise AmespParseError(f"Cartesian Force not found{_source_suffix(source)}")

    for marker_index in reversed(marker_indices):
        rows: dict[int, list[float]] = {}
        sequential_rows: list[list[float]] = []
        for line in contents[marker_index + 1 :]:
            parsed = _force_row(line)
            if parsed is None:
                if (rows or sequential_rows) and not line.strip():
                    break
                continue
            atom_index, components = parsed
            if atom_index is None:
                sequential_rows.append(components)
            elif 1 <= atom_index <= num_atoms:
                rows[atom_index] = components
            if len(rows) == num_atoms:
                return np.asarray(
                    [rows[index] for index in range(1, num_atoms + 1)], dtype=float
                )
            if len(sequential_rows) == num_atoms:
                return np.asarray(sequential_rows, dtype=float)

    raise AmespParseError(
        f"no complete Cartesian Force table with {num_atoms} atoms"
        f"{_source_suffix(source)}"
    )


def _all_ints(tokens: Iterable[str]) -> Optional[list[int]]:
    values: list[int] = []
    try:
        for token in tokens:
            values.append(int(token))
    except ValueError:
        return None
    return values or None


def parse_density_matrix(
    contents: Sequence[str],
    *,
    source: Optional[Union[str, Path]] = None,
    start_marker: str = "Density Matrix:",
    end_marker: str = "Full Mulliken population analysis:",
) -> np.ndarray:
    """Parse Amesp's blocked lower-triangular density-matrix table.

    Repeated symmetric entries are checked for consistency.  A missing or
    truncated matrix raises ``AmespParseError`` instead of producing a partial
    descriptor.
    """

    start_indices = [i for i, line in enumerate(contents) if start_marker in line]
    if not start_indices:
        raise AmespParseError(f"{start_marker} not found{_source_suffix(source)}")
    start = start_indices[-1] + 1
    end = next(
        (i for i in range(start, len(contents)) if end_marker in contents[i]),
        None,
    )
    if end is None:
        raise AmespParseError(f"{end_marker} not found{_source_suffix(source)}")

    columns: Optional[list[int]] = None
    entries: dict[tuple[int, int], float] = {}
    max_index = 0
    for line in contents[start:end]:
        tokens = line.split()
        if not tokens:
            continue
        header = _all_ints(tokens)
        if header is not None:
            columns = header
            max_index = max(max_index, max(header))
            continue
        if columns is None:
            continue
        try:
            row = int(tokens[0])
        except ValueError:
            continue
        try:
            values = [_as_float(token) for token in tokens[1:]]
        except ValueError as exc:
            raise AmespParseError(
                f"malformed density-matrix row{_source_suffix(source)}: {line.rstrip()}"
            ) from exc
        if len(values) > len(columns):
            raise AmespParseError(
                f"too many values in density-matrix row{_source_suffix(source)}: "
                f"{line.rstrip()}"
            )
        max_index = max(max_index, row)
        for column, value in zip(columns, values):
            key = (max(row, column), min(row, column))
            previous = entries.get(key)
            if previous is not None and not np.isclose(previous, value, atol=1e-12):
                raise AmespParseError(
                    f"inconsistent density-matrix entry {key}{_source_suffix(source)}"
                )
            entries[key] = value

    if max_index == 0 or not entries:
        raise AmespParseError(f"empty Density Matrix table{_source_suffix(source)}")

    matrix = np.zeros((max_index, max_index), dtype=float)
    for (row, column), value in entries.items():
        matrix[row - 1, column - 1] = value
        matrix[column - 1, row - 1] = value

    missing_diagonal = [index for index in range(max_index) if (index + 1, index + 1) not in entries]
    if missing_diagonal:
        shown = ", ".join(str(index + 1) for index in missing_diagonal[:8])
        raise AmespParseError(
            f"density matrix is incomplete; missing diagonal entries {shown}"
            f"{_source_suffix(source)}"
        )
    return matrix


def parse_output_file(
    path: Union[str, Path], num_atoms: int, require_force: bool
) -> AmespResult:
    """Parse required DeePaTB fields from an Amesp output file."""

    contents = read_lines(path)
    force = parse_cartesian_force(contents, num_atoms, source=path) if require_force else None
    return AmespResult(energy=parse_energy(contents, source=path), force=force)
