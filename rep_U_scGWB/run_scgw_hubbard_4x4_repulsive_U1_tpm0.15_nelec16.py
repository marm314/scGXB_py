#!/usr/bin/env python

"""
Example: run scGW on the 4x4 (16-site) 2D REPULSIVE Hubbard lattice
FCIDUMP produced by run_4x4_hubbard_repulsive_U1_tpm0.15.py (row_sites
= col_sites = 4, U = +1, t = 1, tiprime = -0.15), at nelec=16 (exact
half filling), and save the full console output alongside it.
Companion to run_scgwb_hubbard_4x4_repulsive_U1_tpm0.15_nelec16.py in
this same directory, and to the nelec=10/nelec=14.4 pairs at this same
U already saved here.

Regenerates FCIDUMP_repulsive_U1_tpm0.15 if it isn't there yet (see
run_4x4_hubbard_repulsive_U1_tpm0.15.py), then runs
../scgw_hubbard.py on it with --nelec 16 and writes
scgw_hubbard_4x4_repulsive_U1_tpm0.15_nelec16_output.txt.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP_repulsive_U1_tpm0.15")
SCRIPT = os.path.join(ROOT, "scgw_hubbard.py")
OUTPUT = os.path.join(HERE, "scgw_hubbard_4x4_repulsive_U1_tpm0.15_nelec16_output.txt")
NELEC = 16
BETA = 100

if __name__ == "__main__":
    if not os.path.exists(FCIDUMP):
        subprocess.run(
            [sys.executable, os.path.join(HERE, "run_4x4_hubbard_repulsive_U1_tpm0.15.py")],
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
