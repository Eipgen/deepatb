"""AO basis used to reproduce Amesp aTB density descriptors in PySCF."""

from __future__ import annotations

# These coefficients are part of the published DeePaTB data pipeline. Keeping
# them in one module prevents descriptor and force-derivative scripts from
# silently using different AO orderings or exponents.
ATB_ORBITAL_BASIS_TEXT = {
    "C": """
C    S
    3.0721175056       -0.0280509700
    1.3687758384       -0.1746882872
    0.3240771938        1.1201153994
P
    2.8721629104        0.2766137964
    0.6812493146        0.6838031157
    0.1731736502        0.3919574022
""",
    "H": """
H    S
    5.2207102776        0.1405037194
    0.5049757957        1.0787664652
    0.0774854869        0.4446345270
""",
    "N": """
N    S
    4.5879484039       -0.1338512778
    1.5800601766        0.1042359172
    0.4429062122        0.7301154137
P
    3.3458608336        0.2623439757
    1.5582459500        0.4014224904
    0.2880171064        0.3919574022
""",
    "O": """
O    S
    5.7040416783       -0.3630816107
    2.0696822173        0.1245625557
    0.8742035501        0.7001154423
P
    5.9584000975        0.2570856555
    1.7024614553        0.2882919113
    0.4774601324        0.3919574022
""",
    "F": """
F    S
    7.4097452381       -0.3032134220
    3.7219494446        0.0857645149
    0.8236853351        0.7001154423
P
    9.8630461453        0.1251103365
    1.5503718659        0.2593507468
    0.4428702207        0.3919574022
""",
    "S": """
S    S
    4.4391218578       -0.3846518685
    0.5714637490        0.2723396978
    0.3241647738        0.9003984332
P
    0.8524431388        0.0042142171
    0.2277542609        0.3375041334
    0.2105670005        0.4620010257
D
    0.7150274233        1.0000000000
""",
    "Cl": """
Cl   S
    6.0668586306       -0.3491429343
    1.0216169791        0.1046966664
    0.3369340209        0.9003984332
P
    1.8620014729        0.0023849980
    0.3309623820        0.6244837006
    0.1568383164        0.4620010257
D
    0.9763895683        1.0000000000
""",
}


def build_atb_orbital_basis(elements=None):
    """Parse the aTB-compatible AO basis for the requested elements."""

    try:
        from pyscf import gto
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError("PySCF is required to parse the aTB orbital basis") from exc

    requested = set(ATB_ORBITAL_BASIS_TEXT if elements is None else elements)
    missing = sorted(requested.difference(ATB_ORBITAL_BASIS_TEXT))
    if missing:
        raise ValueError(
            "the DeePaTB AO basis is unavailable for elements: " + ", ".join(missing)
        )
    return {
        element: gto.basis.parse(ATB_ORBITAL_BASIS_TEXT[element])
        for element in sorted(requested)
    }


def build_atb_molecule(symbols, coordinates_angstrom):
    """Build a PySCF molecule matching Amesp's DeePaTB AO basis ordering."""

    try:
        from pyscf import gto
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError("PySCF is required to build the aTB molecule") from exc

    coordinates = list(coordinates_angstrom)
    if len(symbols) != len(coordinates):
        raise ValueError("symbols and coordinates have different atom counts")
    return gto.M(
        verbose=0,
        atom=list(zip(symbols, coordinates)),
        basis=build_atb_orbital_basis(symbols),
        unit="Angstrom",
    )
