#!/usr/bin/env python

"""
Scan U over the 4x4 (16-site) Hubbard lattice at nelec=10, running
scgf2_hubbard.py at each point, and collect (U, E) into scan/scGF2.txt.

Convergence policy at each U (does NOT restart from the previous point
by default -- each point is tested cold first):
  1. Cold-start (no warm-start data at all) at this U.
  2. If that does NOT converge (the subprocess crashes, or it hits
     --maxiter without ever printing "Converged."), retry ONCE, this
     time warm-started (--restart) from the checkpoint of the last U
     point that DID converge.
  3. If that retry ALSO does not converge, STOP the scan at this U --
     scGF2.txt keeps every U point up to (but not including) this one.

Only a U point that actually converges (cold or via the retry) is
appended to scGF2.txt, and becomes the new "last good" checkpoint that
the NEXT point's potential retry would warm-start from.

ETOL below sets the default energy convergence threshold passed to
every scgf2_hubbard.py subprocess call via its --etol flag: a point
counts as "Converged." once |E_tot - E_tot_prev| drops below ETOL
(double precision) OR |dSigma| < S_TOL (either alone is enough).
Override it at the command line instead of editing this file, e.g.
`python3 scan_scgf2.py --etol 1e-6`.

Nothing here is run automatically -- this file only prepares the scan;
run it explicitly with `python3 scan_scgf2.py` when ready.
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

SCRIPT = os.path.join(ROOT, "scgf2_hubbard.py")
FCIDUMP = os.path.join(HERE, "scan_scgf2_FCIDUMP.tmp")
COLD_CKPT = os.path.join(HERE, "scan_scgf2_cold.tmp.npz")
RETRY_CKPT = os.path.join(HERE, "scan_scgf2_retry.tmp.npz")
GOOD_CKPT = os.path.join(HERE, "scan_scgf2_good.npz")
OUTPUT = os.path.join(HERE, "scGF2.txt")

# ---- lattice / physics parameters -----------------------------------------
ROW_SITES, COL_SITES = 4, 4
NELEC = 10
T = 1.0
BETA = 100.0

# ---- scan range (attractive U, from nearly zero down to strongly
# ---- attractive) --------------------------------------------------------
U_START, U_END, U_STEP = -0.1, -5.0, -0.1

ETOL = None      # default energy convergence threshold, overridable with
                 # --etol at the command line (see module docstring).
                 # None -> scgf2_hubbard.py's own default (1e-8).


def parse_args():
    p = argparse.ArgumentParser(
        description="Scan U over the 4x4 Hubbard lattice with scgf2_hubbard.py.")
    p.add_argument("--etol", type=float, default=ETOL,
                   help="energy convergence threshold passed to every "
                        "scgf2_hubbard.py subprocess call via its own "
                        "--etol flag (double precision; see that script's "
                        "--etol help). Default: this file's ETOL constant "
                        f"({ETOL}), which itself falls back to "
                        "scgf2_hubbard.py's own default (1e-8) when None.")
    return p.parse_args()


_args = parse_args()
ETOL = _args.etol


def init_for(U):
    """--init cdw is NOT an option for this lattice/filling at all: it
    requires nelec_guess to divide evenly among the odd-numbered sites
    (8 of them, for 16 sites), and nelec_guess=10 doesn't (confirmed by
    actually running it against scgw_hubbard.py -- it raises ValueError
    immediately, it doesn't just give a worse answer; scgf2_hubbard.py
    shares the exact same --init cdw code path). So this always uses the
    default 'hf' guess regardless of U; the scan's own retry-from-the-
    last-converged-point logic (see the main loop below) is what has to
    do the job a biased guess would otherwise do if plain RHF ever lands
    in the wrong basin at strongly attractive U."""
    return "hf"


def u_values(u_start, u_end, u_step):
    """u_step's sign must match the direction from u_start to u_end (e.g.
    a NEGATIVE step for a descending -0.1 -> -5.0 range)."""
    n = round((u_end - u_start) / u_step)
    return [u_start + i * u_step for i in range(n + 1)]


def run_scgf2(fcidump, restart_ckpt, U):
    """Run scgf2_hubbard.py warm/cold-starting from (and always saving
    back to) restart_ckpt. Returns (converged, energy, stdout)."""
    cmd = [sys.executable, SCRIPT, fcidump,
           "--nelec", str(NELEC), "--beta", str(BETA), "--init", init_for(U),
           "--restart", restart_ckpt]
    if ETOL is not None:
        cmd += ["--etol", str(ETOL)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    stdout = result.stdout
    converged = "Converged." in stdout
    energy = None
    for line in stdout.splitlines():
        if line.startswith("scGF2 total energy"):
            energy = float(line.split(":", 1)[1])
    return converged, energy, stdout


if __name__ == "__main__":
    with open(OUTPUT, "w") as f:
        f.write("# U        E_scGF2\n")

    for U in u_values(U_START, U_END, U_STEP):
        write_fcidump(FCIDUMP, ROW_SITES, COL_SITES, U, T, 0.0, nelec=NELEC)

        # ---- 1. cold start: force no warm-start data by using a fresh,
        # ---- just-deleted checkpoint path (still passed via --restart so
        # ---- the run's own final state gets saved to it regardless of
        # ---- outcome, for potential reuse below).
        if os.path.exists(COLD_CKPT):
            os.remove(COLD_CKPT)
        converged, energy, stdout = run_scgf2(FCIDUMP, COLD_CKPT, U)
        print(f"U={U:+.4f}  cold-start: converged={converged}  E={energy}")

        if converged:
            shutil.copy(COLD_CKPT, GOOD_CKPT)
        elif os.path.exists(GOOD_CKPT):
            # ---- 2. retry, warm-started from the last U point that
            # ---- converged (copy it first: a failed retry must not
            # ---- corrupt the "last good" checkpoint the NEXT point would
            # ---- also want to fall back on).
            shutil.copy(GOOD_CKPT, RETRY_CKPT)
            converged, energy, stdout = run_scgf2(FCIDUMP, RETRY_CKPT, U)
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
