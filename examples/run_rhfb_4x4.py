#!/usr/bin/env python

"""
Example: run RHFB on the 4x4 (16-site) 2D repulsive Hubbard lattice FCIDUMP
produced by run_4x4_hubbard.py (U=2, t=1), at nelec=10.

For repulsive U, pairing should relax to exactly zero and RHFB should
reduce to the plain RHF answer (verified: matches to full precision) --
this is the basic correctness check for rhfb.py, analogous to how
run_scgw_hubbard_4x4.py exercises scgw_hubbard.py.

Regenerates examples/FCIDUMP if it isn't there yet (see run_4x4_hubbard.py),
then runs examples/../rhfb.py on it with --nelec 10 and writes
examples/rhfb_4x4_output.txt.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP")
SCRIPT = os.path.join(ROOT, "rhfb.py")
OUTPUT = os.path.join(HERE, "rhfb_4x4_output.txt")
NELEC = 10

if __name__ == "__main__":
    if not os.path.exists(FCIDUMP):
        subprocess.run([sys.executable, os.path.join(HERE, "run_4x4_hubbard.py")],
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
