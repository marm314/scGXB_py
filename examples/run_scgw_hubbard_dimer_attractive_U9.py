#!/usr/bin/env python

"""
Example: run scGW on the 2-site (dimer) attractive Hubbard lattice FCIDUMP
examples/FCIDUMP_2e (row_sites=1, col_sites=2, U=-9, t=1), at half filling
(nelec=2), and save the full console output alongside it.

--init cdw is REQUIRED here, not merely a stylistic choice: for the
attractive Hubbard model once |U|>2t per site (here |U|/t=9), the uniform
(symmetric) density is only a saddle point of the RHF energy functional,
and PySCF's default starting guess converges to it, giving E_RHF=-6.5 --
the WRONG, higher-energy solution. --init cdw seeds RHF with a staggered
starting density (electrons only on the odd-numbered sites) so it slides
downhill into the true charge-density-wave minimum, E_RHF=-9.22222222
(matches the analytic E_RHF = U - 2t^2/|U| = -9 - 2/9 for this U/t).

The converged scGW total energy should sit close to the T=0-limit
reference from an independent (Fortran-validated) Bogoliubov-space
translation, scgwb_hubbard_fortran_grids.py -- see that file and
scgwb_hubbard.py's module docstrings: the U=-9 half-filled dimer has an
exact particle-hole/pseudospin SU(2) symmetry making the CDW (scGW) and
paired (scGWB) mean-field solutions -- and, with sign_XoB=+1, their
correlated GW energies too -- degenerate.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP_2e")
SCRIPT = os.path.join(ROOT, "scgw_hubbard.py")
OUTPUT = os.path.join(HERE, "scgw_hubbard_dimer_attractive_U9_output.txt")
BETA = 100

if __name__ == "__main__":
    if not os.path.exists(FCIDUMP):
        sys.exit(f"{FCIDUMP} not found -- this example expects it to be "
                  f"committed alongside this script.")

    result = subprocess.run(
        [sys.executable, SCRIPT, FCIDUMP, "--init", "cdw", "--beta", str(BETA)],
        capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        sys.exit(result.returncode)

    with open(OUTPUT, "w") as f:
        f.write(result.stdout)
    print(f"\nSaved output to {OUTPUT}")
