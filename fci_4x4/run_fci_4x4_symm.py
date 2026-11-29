#!/usr/bin/env python
"""
PySCF FCI for the 4x4 attractive Hubbard lattice, N=10 (5 up, 5 down), t=1, PBC,
using
  * the Abelian mirror symmetry Z2 x Z2 of the torus (row -> -row, col -> -col),
    through PySCF's direct_spin0_symm solver with symmetry-adapted orbitals
    (sector: fully symmetric, wfnsym=0), and
  * a warm start of the CI vector from the previous U point in the chain.

Orbitals: for each direction (4 sites 0..3) the orthonormal set
    e0 = |0>, e2 = |2>, e13 = (|1>+|3>)/sqrt2 (even), o13 = (|1>-|3>)/sqrt2 (odd);
2D orbitals are products; irrep id = parity_row + 2*parity_col (closed under XOR).
The Hamiltonian is only rotated, so energies are unchanged (validated against
the existing FCI values).

Usage: python run_fci_4x4_symm.py [U1 U2 ...]   (|U| values, chained in the order given)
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
NR = NC = 4
N_SITES = NR * NC
NELEC = (5, 5)


def read_h1e_u(filename):
    """Hopping matrix and on-site U from an FCIDUMP-like file."""
    n = None
    h1e = None
    U = None
    in_header = True
    with open(filename) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if in_header:
                m = re.search(r"NORB\s*=\s*(\d+)", line)
                if m:
                    n = int(m.group(1))
                    h1e = np.zeros((n, n))
                if "&END" in line.upper():
                    in_header = False
                continue
            i, j, k, l, val = line.split()
            i, j, k, l, val = int(i), int(j), int(k), int(l), float(val)
            if i == 0 and j == 0 and k == 0 and l == 0:
                continue
            if k == 0 and l == 0:
                h1e[i - 1, j - 1] = h1e[j - 1, i - 1] = val
            elif i == j == k == l:
                U = val
    return n, h1e, U


def symmetry_orbitals():
    s2 = np.sqrt(0.5)
    vecs = [np.array([1.0, 0, 0, 0]), np.array([0, 0, 1.0, 0]),
            s2 * np.array([0, 1.0, 0, 1.0]), s2 * np.array([0, 1.0, 0, -1.0])]
    par = [0, 0, 0, 1]
    cols, orbsym = [], []
    for ir, vr in enumerate(vecs):
        for ic, vc in enumerate(vecs):
            orb = np.zeros(N_SITES)
            for r in range(NR):
                for c in range(NC):
                    orb[r * NC + c] = vr[r] * vc[c]
            cols.append(orb)
            orbsym.append(par[ir] + 2 * par[ic])
    C = np.array(cols).T                       # (site, orbital)
    assert np.allclose(C.T @ C, np.eye(N_SITES))
    return C, orbsym


C_SYM, ORBSYM = symmetry_orbitals()
ORBSYM = np.asarray(ORBSYM, dtype=int)


def load_ref():
    return {round(float(a), 2): float(b)
            for a, b in np.loadtxt(REF, comments="#", usecols=(0, 1))}


def build_hamiltonian(u):
    fcidump = os.path.join(HERE, f"FCIDUMP_4x4_U-{u:.1f}")
    subprocess.run([sys.executable, os.path.join(ROOT, "hubbard_fcidump.py"),
                    "--row_sites", str(NR), "--col_sites", str(NC), "--U", str(-u),
                    "--t", "1.0", "--tiprime", "0.0", "--nelec", "10", "--ms2", "0",
                    "-o", fcidump], check=True, capture_output=True, text=True)
    n, h1e, U = read_h1e_u(fcidump)
    assert n == N_SITES
    h = C_SYM.T @ h1e @ C_SYM
    # on-site U: (ij|kl) = U sum_s C[s,i] C[s,j] C[s,k] C[s,l]
    eri = U * np.einsum('si,sj,sk,sl->ijkl', C_SYM, C_SYM, C_SYM, C_SYM, optimize=True)
    return h, eri


def fci_energy(u, ci0=None):
    h, eri = build_hamiltonian(u)
    cis = fci.direct_spin0_symm.FCI()
    cis.verbose = 5
    cis.stdout = sys.stdout
    cis.conv_tol = 1e-9
    cis.max_cycle = 400
    cis.max_space = 20
    cis.lindep = 1e-12
    cis.orbsym = ORBSYM
    cis.wfnsym = 0
    e, civec = cis.kernel(h, ao2mo.restore(8, eri, N_SITES), N_SITES, NELEC,
                          ci0=None if ci0 is None else [ci0], orbsym=ORBSYM)
    ss, _ = cis.spin_square(civec, N_SITES, NELEC)
    return e, ss, civec


if __name__ == "__main__":
    ref = load_ref()
    todo = [round(float(x), 1) for x in sys.argv[1:]] if len(sys.argv) > 1 else \
        [4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9]
    print(f"threads: {lib.num_threads()}", flush=True)
    if not os.path.exists(OUT):
        with open(OUT, "w") as f:
            f.write("# |U|   E_FCI (a.u.)  [PySCF direct_spin0_symm, 4x4, N=(5,5), t=1, PBC]   S^2\n")
    ci0 = None
    for u in todo:
        t0 = time.time()
        e, ss, ci0 = fci_energy(u, ci0)
        dt = time.time() - t0
        msg = f"U=-{u:.1f}: E_FCI = {e:.10f}  <S^2> = {ss:.2e}  ({dt:.0f} s)"
        if round(u, 2) in ref:
            msg += f"   ref = {ref[round(u, 2)]:.10f}   diff = {e - ref[round(u, 2)]:+.2e}"
        print(msg, flush=True)
        with open(OUT, "a") as f:
            f.write(f"{u:.1f}   {e:.12f}   {ss:.2e}\n")
