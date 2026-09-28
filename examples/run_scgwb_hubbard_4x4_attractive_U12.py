#!/usr/bin/env python

"""
Example: run scGWB (finite-temperature Nambu/Gorkov GW) on the 4x4
(16-site) 2D ATTRACTIVE Hubbard lattice FCIDUMP produced by
run_4x4_hubbard_attractive_U12.py (row_sites = col_sites = 4, U = -12,
t = 1, tiprime = 0), away from half filling at a target of 10 electrons,
and save the full console output alongside it.

--sign-xob 1 is REQUIRED here, not merely a stylistic choice: at this
strength (|U|/t=12) the default sign_xob=-1 (the physically-derived
polarizability) diverges within 2 iterations and crashes (the
mu-bisection bracket breaks once Sigma_c blows up) -- confirmed by
running it directly. sign_xob=+1 (P^(+), the non-physical but
RPA-stable convention for a paired reference -- see scgwb_hubbard.py's
module docstring and Mauricio's Hubbard-dimer notes) converges cleanly
instead, in 11 iterations.

For comparison, at 16/16 electrons (exact half filling) sign_xob=1
still converges at this same U, but far less smoothly (24 iterations,
non-monotonic |dSigma|) -- consistent with half filling being the
CDW/pairing-degenerate point where the RPA landscape is flatter.

Regenerates examples/FCIDUMP_attractive_U12 if it isn't there yet (see
run_4x4_hubbard_attractive_U12.py), then runs examples/../scgwb_hubbard.py
on it with --nelec 10 --sign-xob 1 and writes
examples/scgwb_hubbard_4x4_attractive_U12_output.txt.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP_attractive_U12")
SCRIPT = os.path.join(ROOT, "scgwb_hubbard.py")
OUTPUT = os.path.join(HERE, "scgwb_hubbard_4x4_attractive_U12_output.txt")
NELEC = 10
BETA = 100

if __name__ == "__main__":
    if not os.path.exists(FCIDUMP):
        subprocess.run(
            [sys.executable, os.path.join(HERE, "run_4x4_hubbard_attractive_U12.py")],
            check=True)

    result = subprocess.run(
        [sys.executable, SCRIPT, FCIDUMP,
         "--nelec", str(NELEC), "--beta", str(BETA), "--sign-xob", "1"],
        capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        sys.exit(result.returncode)

    with open(OUTPUT, "w") as f:
        f.write(result.stdout)
    print(f"\nSaved output to {OUTPUT}")
