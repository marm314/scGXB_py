#!/usr/bin/env python

"""
Example: run scGWB (finite-temperature Nambu/Gorkov GW) on the 2-site
(dimer) attractive Hubbard lattice FCIDUMP examples/FCIDUMP_2e
(row_sites=1, col_sites=2, U=-9, t=1), at half filling (nelec=2), and
save the full console output alongside it.

--sign-xob 1 is REQUIRED here, not merely a stylistic choice:
scgwb_hubbard.py's default is sign_xob=-1 (P^(-), the physically-derived
density-density polarizability from Wick's theorem), but that convention
is RPA-unstable for a paired (nonzero Panom) reference -- and this file's
BCS-ansatz guess always builds a paired reference. sign_xob=+1 (P^(+))
is a different, non-physical choice that happens to be RPA-stable for a
paired reference and restores the CDW/pairing pseudospin degeneracy at
the RPA level (see scgwb_hubbard.py's module docstring and Mauricio's
Hubbard-dimer notes, Sec. 13) -- it is what makes the comparison below
meaningful at all.

The converged scGWB total energy should sit close to the scGW result
from the companion example run_scgw_hubbard_dimer_attractive_U9.py (see
that script), and to the T=0-limit reference from an independent
(Fortran-validated) Bogoliubov-space translation,
scgwb_hubbard_fortran_grids.py: the U=-9 half-filled dimer has an exact
particle-hole/pseudospin SU(2) symmetry making the CDW (scGW) and paired
(scGWB) mean-field solutions -- and, with sign_XoB=+1, their correlated
GW energies too -- degenerate.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP_2e")
SCRIPT = os.path.join(ROOT, "scgwb_hubbard.py")
OUTPUT = os.path.join(HERE, "scgwb_hubbard_dimer_attractive_U9_output.txt")
BETA = 100

if __name__ == "__main__":
    if not os.path.exists(FCIDUMP):
        sys.exit(f"{FCIDUMP} not found -- this example expects it to be "
                  f"committed alongside this script.")

    result = subprocess.run(
        [sys.executable, SCRIPT, FCIDUMP, "--sign-xob", "1", "--beta", str(BETA)],
        capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        sys.exit(result.returncode)

    with open(OUTPUT, "w") as f:
        f.write(result.stdout)
    print(f"\nSaved output to {OUTPUT}")
