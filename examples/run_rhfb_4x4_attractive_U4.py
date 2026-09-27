#!/usr/bin/env python

"""
Example: run RHFB on the 4x4 (16-site) 2D attractive Hubbard lattice
FCIDUMP produced by run_4x4_hubbard_attractive_U4.py (U=-4, t=1), at
nelec=10 -- away from half filling, where the single-particle gap is
sizeable (2.0).

With the weaker U=-2 at this SAME filling, pairing relaxes to exactly
zero (see run_rhfb_4x4.py's repulsive case for the analogous zero-pairing
check, and the module docstring of run_4x4_hubbard_attractive_U4.py).
U=-4 is strong enough to overcome that gap: this converges to a
genuinely nonzero pairing solution, with RHFB total energy below RHF's.

Regenerates examples/FCIDUMP_attractive_U4 if it isn't there yet (see
run_4x4_hubbard_attractive_U4.py), then runs examples/../rhfb.py on it
with --nelec 10 and writes examples/rhfb_4x4_attractive_U4_output.txt.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP_attractive_U4")
SCRIPT = os.path.join(ROOT, "rhfb.py")
OUTPUT = os.path.join(HERE, "rhfb_4x4_attractive_U4_output.txt")
NELEC = 10

if __name__ == "__main__":
    if not os.path.exists(FCIDUMP):
        subprocess.run(
            [sys.executable, os.path.join(HERE, "run_4x4_hubbard_attractive_U4.py")],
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
