"""Physical constants and unit conversions used throughout DeePaTB."""

BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_TO_EV = 27.211386245988
HARTREE_TO_KCAL_PER_MOL = 627.5094740631

# All values convert the named force unit to Hartree/Bohr.  Keeping one
# canonical internal unit avoids silent sign/unit drift between Amesp, labels,
# training, and inference.
FORCE_TO_HARTREE_PER_BOHR = {
    "hartree/bohr": 1.0,
    "eh/bohr": 1.0,
    "au": 1.0,
    "a.u.": 1.0,
    "hartree/angstrom": BOHR_TO_ANGSTROM,
    "eh/angstrom": BOHR_TO_ANGSTROM,
    "ev/angstrom": BOHR_TO_ANGSTROM / HARTREE_TO_EV,
    "kcal/mol/angstrom": BOHR_TO_ANGSTROM / HARTREE_TO_KCAL_PER_MOL,
}
