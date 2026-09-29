#!/usr/bin/env python

"""
Example: run scGW on the 4x4 (16-site) 2D REPULSIVE Hubbard lattice
FCIDUMP produced by run_4x4_hubbard_repulsive_U2_tpm0.15.py (row_sites
= col_sites = 4, U = +2, t = 1, tiprime = -0.15), at nelec=10 (away
from half filling, same electron count as the tiprime=0 cases in this
directory), and save the full console output alongside it. Companion
to run_scgwb_hubbard_4x4_repulsive_U2_tpm0.15_nelec10.py in this same
directory, and to the filling=0.9 (nelec=14.4) pair at this same U
already saved here.

Regenerates FCIDUMP_repulsive_U2_tpm0.15 if it isn't there yet (see
run_4x4_hubbard_repulsive_U2_tpm0.15.py), then runs
../scgw_hubbard.py on it with --nelec 10 and writes
scgw_hubbard_4x4_repulsive_U2_tpm0.15_nelec10_output.txt.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP_repulsive_U2_tpm0.15")
SCRIPT = os.path.join(ROOT, "scgw_hubbard.py")
OUTPUT = os.path.join(HERE, "scgw_hubbard_4x4_repulsive_U2_tpm0.15_nelec10_output.txt")
NELEC = 10
BETA = 100

if __name__ == "__main__":
    if not os.path.exists(FCIDUMP):
        subprocess.run(
            [sys.executable, os.path.join(HERE, "run_4x4_hubbard_repulsive_U2_tpm0.15.py")],
            check=True)

    result = subprocess.run(
        [sys.executable, SCRIPT, FCIDUMP,
         "--nelec", str(NELEC), "--beta", str(BETA)],
        capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        sys.exit(result.returncode)

    with open(OUTPUT, "w") as f:
        f.write(result.stdout)
    print(f"\nSaved output to {OUTPUT}")
