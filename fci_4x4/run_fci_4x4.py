#!/usr/bin/env python
"""
PySCF FCI for the 4x4 attractive Hubbard lattice, N=10 (5 up, 5 down), t=1,
periodic boundary conditions, on all available OpenMP threads.

Validation points (already in quack/.../16sites/fci/10e/fci_scan.txt) are
recomputed first and compared; then the missing points are computed.
Results are appended to Efci_pyscf_4x4.txt as   |U|   E_FCI (a.u.).

Usage: python run_fci_4x4.py [U1 U2 ...]     (|U| values; default: validation + missing)
"""
import os
import re
import subprocess
import sys
import time

import numpy as np
from pyscf import ao2mo, fci, lib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REF = "/home/marm314/TITOU/HFB/quack/attractive_hubbard/16sites/fci/10e/fci_scan.txt"
OUT = os.path.join(HERE, "Efci_pyscf_4x4.txt")

N_SITES = 16
NELEC = (5, 5)


def read_fcidump(filename):
    header, body, in_header = {}, [], True
    with open(filename) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if in_header:
                m = re.search(r"NORB\s*=\s*(\d+)", line)
                if m:
                    header["NORB"] = int(m.group(1))
                if "&END" in line.upper():
                    in_header = False
                continue
            body.append(line)
    n = header["NORB"]
    h1e = np.zeros((n, n))
    eri = np.zeros((n, n, n, n))
    for line in body:
        i, j, k, l, val = line.split()
        i, j, k, l, val = int(i), int(j), int(k), int(l), float(val)
        if i == 0 and j == 0 and k == 0 and l == 0:
            continue
        if k == 0 and l == 0:
            h1e[i - 1, j - 1] = h1e[j - 1, i - 1] = val
        else:
            p, q, r, s = i - 1, j - 1, k - 1, l - 1
            for a, b, c, d in ((p, q, r, s), (q, p, r, s), (p, q, s, r), (q, p, s, r),
                               (r, s, p, q), (s, r, p, q), (r, s, q, p), (s, r, q, p)):
                eri[a, b, c, d] = val
    return n, h1e, eri


def fci_energy(u):
    fcidump = os.path.join(HERE, f"FCIDUMP_4x4_U-{u:.1f}")
    subprocess.run([sys.executable, os.path.join(ROOT, "hubbard_fcidump.py"),
                    "--row_sites", "4", "--col_sites", "4", "--U", str(-u),
                    "--t", "1.0", "--tiprime", "0.0", "--nelec", "10", "--ms2", "0",
                    "-o", fcidump], check=True, capture_output=True, text=True)
    n, h1e, eri = read_fcidump(fcidump)
    assert n == N_SITES
    cis = fci.direct_spin0.FCI()          # singlet-adapted (ground state has <S^2>=0, checked below)
    cis.verbose = 5                      # print every Davidson iteration
    cis.stdout = sys.stdout
    cis.conv_tol = 1e-9
    cis.max_cycle = 400
    cis.max_space = 20
    cis.lindep = 1e-12
    e, civec = cis.kernel(h1e, ao2mo.restore(8, eri, n), n, NELEC)
    ss, mult = cis.spin_square(civec, n, NELEC)
    return e, ss


def load_ref():
    d = {}
    for a, b in np.loadtxt(REF, comments="#", usecols=(0, 1)):
        d[round(float(a), 2)] = float(b)
    return d


if __name__ == "__main__":
    ref = load_ref()
    print(f"threads: {lib.num_threads()}", flush=True)
    if len(sys.argv) > 1:
        todo = [round(float(x), 1) for x in sys.argv[1:]]
    else:
        todo = [4.1, 4.0, 4.3, 4.6, 5.0] + [4.2, 4.4, 4.5, 4.7, 4.8, 4.9]
    if not os.path.exists(OUT):
        with open(OUT, "w") as f:
            f.write("# |U|   E_FCI (a.u.)  [PySCF direct_spin0, 4x4, N=(5,5), t=1, PBC]   S^2\n")
    for u in todo:
        t0 = time.time()
        e, ss = fci_energy(u)
        dt = time.time() - t0
        msg = f"U=-{u:.1f}: E_FCI = {e:.10f}  <S^2> = {ss:.2e}  ({dt:.0f} s)"
        if round(u, 2) in ref:
            msg += f"   ref = {ref[round(u, 2)]:.10f}   diff = {e - ref[round(u, 2)]:+.2e}"
        print(msg, flush=True)
        with open(OUT, "a") as f:
            f.write(f"{u:.1f}   {e:.12f}   {ss:.2e}\n")
