#!/usr/bin/env python

"""
Example: run RHFB on the 4x4 (16-site) 2D attractive Hubbard lattice
FCIDUMP produced by run_4x4_hubbard_attractive.py (U=-2, t=1), AT HALF
FILLING (nelec=16) -- the massive 6-fold degeneracy at the Fermi level
there is exactly where a pairing instability is expected.

Unlike nelec=10 with this same U=-2 (where the single-particle gap is
sizeable and pairing relaxes to zero, see run_rhfb_4x4_attractive_U4.py
for the case where a stronger U does overcome a similar gap), this
converges to a genuinely nonzero pairing solution: RHFB total energy is
lower than plain RHF, and the quasiparticle spectrum shows a real gap
opening at the Fermi level where the normal state had none.

Regenerates examples/FCIDUMP_attractive if it isn't there yet (see
run_4x4_hubbard_attractive.py), then runs examples/../rhfb.py on it with
--nelec 16 and writes examples/rhfb_4x4_attractive_halffilling_output.txt.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP_attractive")
SCRIPT = os.path.join(ROOT, "rhfb.py")
OUTPUT = os.path.join(HERE, "rhfb_4x4_attractive_halffilling_output.txt")
NELEC = 16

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
