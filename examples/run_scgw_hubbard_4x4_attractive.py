#!/usr/bin/env python

"""
Example: run scGW on the 4x4 (16-site) 2D ATTRACTIVE Hubbard lattice FCIDUMP
produced by run_4x4_hubbard_attractive.py (row_sites = col_sites = 4, U = -2,
t = 1, tiprime = 0), away from half filling at a target of 10 electrons, and
save the full console output alongside it.

This exercises the signed-RI extension of scgw_hubbard.py: the on-site U<0
term gives a negative auxiliary eigenvalue, so the RPA screened interaction
is solved with the general (non-identity) bare metric v = diag(sign) rather
than the textbook Wc=(1-Pi)^-1 Pi. At 10/16 electrons (away from half
filling) this converges cleanly; AT HALF FILLING (nelec=16) it does not --
ph-RPA hits a pairing/CDW-type instability there, a known limitation of
this method for attractive interactions, not a code bug.

Regenerates examples/FCIDUMP_attractive if it isn't there yet (see
run_4x4_hubbard_attractive.py), then runs examples/../scgw_hubbard.py on it
with --nelec 10 and writes examples/scgw_hubbard_4x4_attractive_output.txt.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP_attractive")
SCRIPT = os.path.join(ROOT, "scgw_hubbard.py")
OUTPUT = os.path.join(HERE, "scgw_hubbard_4x4_attractive_output.txt")
NELEC = 10

if __name__ == "__main__":
    if not os.path.exists(FCIDUMP):
        subprocess.run(
            [sys.executable, os.path.join(HERE, "run_4x4_hubbard_attractive.py")],
            check=True)

    result = subprocess.run(
        [sys.executable, SCRIPT, FCIDUMP, "--nelec", str(NELEC)],
        capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        sys.exit(result.returncode)

    with open(OUTPUT, "w") as f:
        f.write(result.stdout)
    print(f"\nSaved output to {OUTPUT}")
