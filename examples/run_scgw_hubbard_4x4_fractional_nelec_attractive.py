#!/usr/bin/env python

"""
Example: run scGW on the same 4x4 attractive Hubbard lattice as
run_scgw_hubbard_4x4_attractive.py (U=-2, t=1), but at a FRACTIONAL
electron count, nelec=9.95, instead of an integer filling -- the
attractive-U counterpart of run_scgw_hubbard_4x4_fractional_nelec.py.

--nelec accepts any real value: the finite-temperature chemical-potential
root-find targets it directly (the converged density matrix traces to
9.95, i.e. 4.975 per spin channel). The initial guess (RHF here, --init
hf is the default) still needs an even integer occupation, so it is
built at the nearest even integer instead (nelec_guess=10 for a request
of 9.95); scgw_hubbard.py prints this explicitly.

WHY nelec=9.95 SPECIFICALLY: for this attractive lattice (U=-2, t=1,
4x4), ph-RPA/GW convergence turns out to be far more fragile than for the
repulsive case -- a systematic scan (cross-checked with a DIIS-accelerated
variant, which converges known-good cases in ~4x fewer iterations but
still fails exactly where plain mixing fails, ruling out "just needs
better mixing") found only narrow windows of fillings that actually
converge: nelec in roughly [1.5,1.9] near-empty, [9.95,10.05] right around
nelec=10, and (already documented) nelec=10 itself and nelec=16 (half
filling) sit right at/near a genuine ph-RPA pairing/CDW-type instability.
9.9, 10.1, and most other fillings tried (4, 6, 8, 10.3, 10.5, 12, 14, ...)
run to MAXITER oscillating without converging, and a few (10.7) diverge
outright and crash the mu root-find. nelec=9.95 was picked because it
converges cleanly AND sits right at the edge of the physically relevant
near-half-filling regime, rather than the near-empty [1.5,1.9] window.

Regenerates examples/FCIDUMP_attractive if it isn't there yet (see
run_4x4_hubbard_attractive.py), then runs examples/../scgw_hubbard.py on it
with --nelec 9.95 and writes
examples/scgw_hubbard_4x4_fractional_nelec_attractive_output.txt.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP_attractive")
SCRIPT = os.path.join(ROOT, "scgw_hubbard.py")
OUTPUT = os.path.join(HERE, "scgw_hubbard_4x4_fractional_nelec_attractive_output.txt")
NELEC = 9.95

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
