#!/usr/bin/env python

"""
Example / consistency check: run scGW on the same 4x4 repulsive Hubbard
lattice as run_scgw_hubbard_4x4.py (U=2, t=1, nelec=10), but starting the
fixed single-particle basis from a bare core-Hamiltonian diagonalization
(--init core) instead of a converged RHF (--init hf, the default).

The self-consistency loop rebuilds the full mean field (dF) and self-energy
from scratch regardless of the starting basis, so both should converge to
the SAME final scGW total energy and density matrix -- only the reported
"reference" energy and (usually) the iteration count differ. Compare this
file's saved output to scgw_hubbard_4x4_output.txt: the "RHF"/"Core-guess"
line differs, everything from "scGW total energy" onward should match.

Regenerates examples/FCIDUMP if it isn't there yet (see run_4x4_hubbard.py),
then runs examples/../scgw_hubbard.py on it with --nelec 10 --init core and
writes examples/scgw_hubbard_4x4_core_init_output.txt.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FCIDUMP = os.path.join(HERE, "FCIDUMP")
SCRIPT = os.path.join(ROOT, "scgw_hubbard.py")
OUTPUT = os.path.join(HERE, "scgw_hubbard_4x4_core_init_output.txt")
NELEC = 10

if __name__ == "__main__":
    if not os.path.exists(FCIDUMP):
        subprocess.run([sys.executable, os.path.join(HERE, "run_4x4_hubbard.py")],
                        check=True)

    result = subprocess.run(
        [sys.executable, SCRIPT, FCIDUMP, "--nelec", str(NELEC), "--init", "core"],
        capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        sys.exit(result.returncode)

    with open(OUTPUT, "w") as f:
        f.write(result.stdout)
    print(f"\nSaved output to {OUTPUT}")
