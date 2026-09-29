#!/usr/bin/env python

"""
Example: run scGWB (finite-temperature Nambu/Gorkov GW) on the 4x4
(16-site) 2D REPULSIVE Hubbard lattice FCIDUMP produced by
run_4x4_hubbard_repulsive_U2_tpm0.15.py (row_sites = col_sites = 4,
U = +2, t = 1, tiprime = -0.15), at a filling of 0.9
(nelec = 0.9*16 = 14.4), and save the full console output alongside
it. Companion to
run_scgw_hubbard_4x4_repulsive_U2_tpm0.15_nelec14.4.py in this same
directory.

As with the other repulsive-U cases in this directory, this uses
scgwb_hubbard.py's own default --sign-xob -1 and default --etol/beta;
Panom is expected to relax to ~0. --maxiter 400 since off-integer
fillings, especially with a near-degenerate RHF spectrum, can need
many iterations for Panom to fully relax.

Regenerates FCIDUMP_repulsive_U2_tpm0.15 if it isn't there yet (see
run_4x4_hubbard_repulsive_U2_tpm0.15.py), then runs
../scgwb_hubbard.py on it with --nelec 14.4 --maxiter 400 and writes
scgwb_hubbard_4x4_repulsive_U2_tpm0.15_nelec14.4_output.txt.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP_repulsive_U2_tpm0.15")
SCRIPT = os.path.join(ROOT, "scgwb_hubbard.py")
OUTPUT = os.path.join(HERE, "scgwb_hubbard_4x4_repulsive_U2_tpm0.15_nelec14.4_output.txt")
NELEC = 14.4  # filling = 0.9 on 16 sites
BETA = 100
MAXITER = 400

if __name__ == "__main__":
    if not os.path.exists(FCIDUMP):
        subprocess.run(
            [sys.executable, os.path.join(HERE, "run_4x4_hubbard_repulsive_U2_tpm0.15.py")],
            check=True)

    result = subprocess.run(
        [sys.executable, SCRIPT, FCIDUMP,
         "--nelec", str(NELEC), "--beta", str(BETA), "--maxiter", str(MAXITER)],
        capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        sys.exit(result.returncode)

    with open(OUTPUT, "w") as f:
        f.write(result.stdout)
    print(f"\nSaved output to {OUTPUT}")
