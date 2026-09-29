#!/usr/bin/env python

"""
Scan U over the 4x4 (16-site) Hubbard lattice at nelec=10, running
scgwb_hubbard.py at each point, and collect (U, E) into scan/scGWB.txt.

Same convergence policy as the companion scan_scgw.py (see its
docstring for the full rationale): cold-start first; on failure, retry
ONCE warm-started from the last U point that converged; if that retry
also fails, stop the scan at this U.

SIGN_XOB below controls which anomalous-channel sign convention is
used for every point in the scan (see scgwb_hubbard.py's own --sign-xob
help and this project's README section 5 for the physics): None uses
scgwb_hubbard.py's own default (-1, the physically-derived
polarizability, but RPA-unstable for a paired reference); 1.0 uses the
convention already validated as RPA-stable for a paired reference
(e.g. examples/run_scgwb_hubbard_dimer_attractive_U9.py). Left at None
here deliberately, so a first run of this scan is itself informative
about where (if anywhere) the physical convention holds up over this
range -- change it to 1.0 before running if you specifically want the
stable-convention scan instead.

ETOL below sets the default energy convergence threshold passed to
every scgwb_hubbard.py subprocess call via its --etol flag: a point
counts as "Converged." once |E_tot - E_tot_prev| drops below ETOL
(double precision) OR |dSigma| < S_TOL (either alone is enough --
scgwb_hubbard.py's convergence test is an "or", not an "and"). Override
it at the command line instead of editing this file, e.g.
`python3 scan_scgwb.py --etol 1e-6`.

Nothing here is run automatically -- this file only prepares the scan;
run it explicitly with `python3 scan_scgwb.py` when ready.
"""

import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from hubbard_fcidump import write_fcidump  # noqa: E402

SCRIPT = os.path.join(ROOT, "scgwb_hubbard.py")
FCIDUMP = os.path.join(HERE, "scan_scgwb_FCIDUMP.tmp")
COLD_CKPT = os.path.join(HERE, "scan_scgwb_cold.tmp.npz")
RETRY_CKPT = os.path.join(HERE, "scan_scgwb_retry.tmp.npz")
GOOD_CKPT = os.path.join(HERE, "scan_scgwb_good.npz")
OUTPUT = os.path.join(HERE, "scGWB.txt")

# ---- lattice / physics parameters -----------------------------------------
ROW_SITES, COL_SITES = 4, 4
NELEC = 10
T = 1.0
BETA = 100.0
SIGN_XOB = None  # None -> scgwb_hubbard.py's own default (-1); set to 1.0
                 # for the RPA-stable-on-a-paired-reference convention.
ETOL = None      # default energy convergence threshold, overridable with
                 # --etol at the command line (see module docstring).
                 # None -> scgwb_hubbard.py's own default (1e-8).

# ---- scan range (attractive U, from nearly zero down to strongly
# ---- attractive) --------------------------------------------------------
U_START, U_END, U_STEP = -0.1, -5.0, -0.1


def parse_args():
    p = argparse.ArgumentParser(
        description="Scan U over the 4x4 Hubbard lattice with scgwb_hubbard.py.")
    p.add_argument("--etol", type=float, default=ETOL,
                   help="energy convergence threshold passed to every "
                        "scgwb_hubbard.py subprocess call via its own "
                        "--etol flag (double precision; see that script's "
                        "--etol help). Default: this file's ETOL constant "
                        f"({ETOL}), which itself falls back to "
                        "scgwb_hubbard.py's own default (1e-8) when None.")
    return p.parse_args()


_args = parse_args()
ETOL = _args.etol


def u_values(u_start, u_end, u_step):
    """u_step's sign must match the direction from u_start to u_end (e.g.
    a NEGATIVE step for a descending -0.1 -> -5.0 range)."""
    n = round((u_end - u_start) / u_step)
    return [u_start + i * u_step for i in range(n + 1)]


def run_scgwb(fcidump, restart_ckpt):
    """Run scgwb_hubbard.py warm/cold-starting from (and always saving
    back to) restart_ckpt. Returns (converged, energy, stdout)."""
    cmd = [sys.executable, SCRIPT, fcidump,
           "--nelec", str(NELEC), "--beta", str(BETA),
           "--restart", restart_ckpt]
    if SIGN_XOB is not None:
        cmd += ["--sign-xob", str(SIGN_XOB)]
    if ETOL is not None:
        cmd += ["--etol", str(ETOL)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    stdout = result.stdout
    converged = "Converged." in stdout
    energy = None
    for line in stdout.splitlines():
        if line.startswith("scGWB total energy"):
            energy = float(line.split(":", 1)[1])
    return converged, energy, stdout


if __name__ == "__main__":
    with open(OUTPUT, "w") as f:
        f.write("# U        E_scGWB\n")

    for U in u_values(U_START, U_END, U_STEP):
        write_fcidump(FCIDUMP, ROW_SITES, COL_SITES, U, T, 0.0, nelec=NELEC)

        # ---- 1. cold start: force no warm-start data by using a fresh,
        # ---- just-deleted checkpoint path (still passed via --restart so
        # ---- the run's own final state gets saved to it regardless of
        # ---- outcome, for potential reuse below).
        if os.path.exists(COLD_CKPT):
            os.remove(COLD_CKPT)
        converged, energy, stdout = run_scgwb(FCIDUMP, COLD_CKPT)
        print(f"U={U:+.4f}  cold-start: converged={converged}  E={energy}")

        if converged:
            shutil.copy(COLD_CKPT, GOOD_CKPT)
        elif os.path.exists(GOOD_CKPT):
            # ---- 2. retry, warm-started from the last U point that
            # ---- converged (copy it first: a failed retry must not
            # ---- corrupt the "last good" checkpoint the NEXT point would
            # ---- also want to fall back on).
            shutil.copy(GOOD_CKPT, RETRY_CKPT)
            converged, energy, stdout = run_scgwb(FCIDUMP, RETRY_CKPT)
            print(f"U={U:+.4f}  retry (warm from last good): "
                  f"converged={converged}  E={energy}")
            if converged:
                shutil.copy(RETRY_CKPT, GOOD_CKPT)

        if not converged:
            print(f"U={U:+.4f}: failed to converge even after the "
                  f"warm-start retry -- stopping the scan here.")
            print("\n--- last stdout for inspection ---")
            print(stdout)
            break

        with open(OUTPUT, "a") as f:
            f.write(f"{U:.4f}  {energy:.10f}\n")

    print(f"\nScan finished. Results in {OUTPUT}")
