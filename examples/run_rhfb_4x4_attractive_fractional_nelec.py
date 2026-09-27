#!/usr/bin/env python

"""
Example: run RHFB on the 4x4 (16-site) 2D attractive Hubbard lattice
FCIDUMP produced by run_4x4_hubbard_attractive.py (U=-2, t=1), at TWO
fractional electron counts away from half filling: nelec=9.9 and 10.1.

Why these two specifically: scgw_hubbard.py's particle-hole RPA genuinely
fails to converge at exactly these fillings for this same lattice (see
the README's "Attractive U" section and
run_scgw_hubbard_4x4_fractional_nelec_attractive.py) -- a real pairing/
CDW-type instability that ph-RPA cannot represent. RHFB is the right
mean-field tool for exactly that regime: both fillings converge here
cleanly and quickly (dConv -> ~1e-10, genuine full convergence, not the
zero-mode-limited case that a REPULSIVE lattice at a similar fractional
filling runs into -- see rhfb.py's DIIS_TRUST docstring), with real,
non-negligible pairing amplitude (||Panom||~0.24, growing smoothly and
symmetrically on both sides of nelec=10).

Regenerates examples/FCIDUMP_attractive if it isn't there yet (see
run_4x4_hubbard_attractive.py), then runs examples/../rhfb.py on it with
--nelec 9.9 and --nelec 10.1, writing
examples/rhfb_4x4_attractive_nelec9.9_output.txt and
examples/rhfb_4x4_attractive_nelec10.1_output.txt.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP_attractive")
SCRIPT = os.path.join(ROOT, "rhfb.py")
NELECS = [9.9, 10.1]

if __name__ == "__main__":
    if not os.path.exists(FCIDUMP):
        subprocess.run(
            [sys.executable, os.path.join(HERE, "run_4x4_hubbard_attractive.py")],
            check=True)

    for nelec in NELECS:
        output = os.path.join(HERE, f"rhfb_4x4_attractive_nelec{nelec}_output.txt")
        result = subprocess.run(
            [sys.executable, SCRIPT, FCIDUMP, "--nelec", str(nelec)],
            capture_output=True, text=True)
        print(result.stdout)
        if result.returncode != 0:
            print(result.stderr, file=sys.stderr)
            sys.exit(result.returncode)

        with open(output, "w") as f:
            f.write(result.stdout)
        print(f"\nSaved output to {output}")
