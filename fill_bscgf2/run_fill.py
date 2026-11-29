#!/usr/bin/env python
"""
Fills missing Bog. scGF2 points (finite-T Python code, beta=100) with a chained
warm start inside each task.

Usage:  python run_fill.py TASK
  TASK = 2x8_weak_to_gap : 2x8 N=6,  U/t = -3.4, -3.2, -3.0 (warm from ckpt_U-3.6.npz)
         2x8_0.8         : 2x8 N=6,  U/t = -0.8 (cold start)
         4x4_high        : 4x4 N=10, U/t = -4.4 (cold) then -4.2 (warm)
         4x4_3.2         : 4x4 N=10, U/t = -3.2 (cold)
Results appended to E_<TASK>.txt   (|U|  E).
"""
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
SCAN8 = os.path.join(ROOT, "scan_2x8_gf2b")

TASKS = {
    "2x8_weak_to_gap": dict(rows=2, cols=8, nelec=6, Us=[3.4, 3.2, 3.0],
                            start=os.path.join(SCAN8, "ckpt_U-3.6.npz")),
    "2x8_0.8": dict(rows=2, cols=8, nelec=6, Us=[0.8], start=None),
    "4x4_high": dict(rows=4, cols=4, nelec=10, Us=[4.4, 4.2], start=None),
    "4x4_3.2": dict(rows=4, cols=4, nelec=10, Us=[3.2], start=None),
    "4x4_back": dict(rows=4, cols=4, nelec=10, Us=[5.0, 4.8, 4.6, 4.4, 4.2], start=None),
    "4x4_chain": dict(rows=4, cols=4, nelec=10, Us=[3.2, 3.4, 3.6, 3.8, 4.0, 4.2, 4.4], start=None),
}

task = sys.argv[1]
T = TASKS[task]
chain = os.path.join(HERE, f"ckpt_chain_{task}.npz")
if T["start"] and os.path.exists(T["start"]):
    shutil.copy(T["start"], chain)
elif os.path.exists(chain):
    os.remove(chain)
out_energies = os.path.join(HERE, f"E_{task}.txt")

for u in T["Us"]:
    tag = f"{task}_U-{u:.1f}"
    fcidump = os.path.join(HERE, f"FCIDUMP_{tag}")
    subprocess.run([PY, os.path.join(ROOT, "hubbard_fcidump.py"),
                    "--row_sites", str(T["rows"]), "--col_sites", str(T["cols"]),
                    "--U", str(-u), "--t", "1.0", "--tiprime", "0.0",
                    "--nelec", str(T["nelec"]), "--ms2", "0", "-o", fcidump],
                   check=True, capture_output=True, text=True)
    out_file = os.path.join(HERE, f"out_{tag}.txt")
    with open(out_file, "w") as fo:
        res = subprocess.run([PY, "-u", os.path.join(ROOT, "scgf2b_hubbard.py"), fcidump,
                              "--nelec", str(T["nelec"]), "--beta", "100", "--restart", chain]
                             + (["--etol", os.environ["FILL_ETOL"]] if os.environ.get("FILL_ETOL") else []),
                             stdout=fo, stderr=subprocess.DEVNULL, text=True)
    text = open(out_file).read()
    m = re.search(r"Bog\. scGF2 total energy : (-?\d+\.\d+)", text)
    conv = "Converged." in text
    pan = re.findall(r"\|\|Panom\|\| = ([0-9.eE+-]+)", text)
    if res.returncode != 0 or not m or not conv:
        print(f"{tag}: FAILED / not converged (rc={res.returncode}, converged={conv})", flush=True)
        break
    shutil.copy(chain, os.path.join(HERE, f"ckpt_{tag}.npz"))
    with open(out_energies, "a") as f:
        f.write(f"{u:.1f}   {float(m.group(1)):.8f}   ||Panom||={pan[-1] if pan else '?'}\n")
    print(f"{tag}: E = {m.group(1)}  ||Panom|| = {pan[-1] if pan else '?'}", flush=True)
