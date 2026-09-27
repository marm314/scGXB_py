#!/usr/bin/env python

"""
Example: run scGW on the same 4x4 repulsive Hubbard lattice as
run_scgw_hubbard_4x4.py (U=2, t=1), but at a FRACTIONAL electron count,
nelec=10.5, instead of an integer filling.

--nelec accepts any real value: the finite-temperature chemical-potential
root-find targets it directly (the converged density matrix traces to
10.5, i.e. 5.25 per spin channel). The initial guess (RHF here, --init hf
is the default) still needs an even integer occupation, so it is built at
the nearest even integer instead (nelec_guess=10 for a request of 10.5);
scgw_hubbard.py prints this explicitly. See --nelec's help text and the
README for the (documented) odd-integer tie-breaking rule.

Regenerates examples/FCIDUMP if it isn't there yet (see run_4x4_hubbard.py),
then runs examples/../scgw_hubbard.py on it with --nelec 10.5 and writes
examples/scgw_hubbard_4x4_fractional_nelec_output.txt.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP")
SCRIPT = os.path.join(ROOT, "scgw_hubbard.py")
OUTPUT = os.path.join(HERE, "scgw_hubbard_4x4_fractional_nelec_output.txt")
NELEC = 10.5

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
