#!/usr/bin/env python

"""
Example: run scGWB (finite-temperature Nambu/Gorkov GW) on the 4x4
(16-site) 2D REPULSIVE Hubbard lattice FCIDUMP produced by
run_4x4_hubbard_repulsive_U2_tp0.25.py (row_sites = col_sites = 4,
U = +2, t = 1, tiprime = 0.25), away from half filling at a target of
9.9 electrons, and save the full console output alongside it.
Companion to run_scgw_hubbard_4x4_repulsive_U2_tp0.25.py in this same
directory.

As with the tiprime=0 case in this directory, repulsive U gives no
physical driving force for pairing, so this uses scgwb_hubbard.py's
own default --sign-xob -1 and default --etol/beta; Panom is expected
to relax to ~0.

Regenerates FCIDUMP_repulsive_U2_tp0.25 if it isn't there yet (see
run_4x4_hubbard_repulsive_U2_tp0.25.py), then runs
../scgwb_hubbard.py on it with --nelec 9.9 --maxiter 400 (this
off-integer filling needs more iterations for Panom to fully relax to
zero than the tiprime=0/nelec=10 cases in this directory) and writes
scgwb_hubbard_4x4_repulsive_U2_tp0.25_output.txt.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP_repulsive_U2_tp0.25")
SCRIPT = os.path.join(ROOT, "scgwb_hubbard.py")
OUTPUT = os.path.join(HERE, "scgwb_hubbard_4x4_repulsive_U2_tp0.25_output.txt")
NELEC = 9.9
BETA = 100
MAXITER = 400

if __name__ == "__main__":
    if not os.path.exists(FCIDUMP):
        subprocess.run(
            [sys.executable, os.path.join(HERE, "run_4x4_hubbard_repulsive_U2_tp0.25.py")],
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
