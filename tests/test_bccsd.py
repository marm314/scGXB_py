#!/usr/bin/env python3
"""Tests for bccsd_hubbard.py (numpy/scipy only).

1. ccsd() against an independent Fock-space CCSD (matrix exponentials) on a
   random Hamiltonian with a NON-HF reference (f_ov != 0).
2. 2-particle case: CCSD is exact -> equals FCI.
3. Hubbard dimer: BCCSD(2 sites, 2 electrons) == exact diagonalisation.
Run:  python3 tests/test_bccsd.py
"""
import itertools, os, sys
import numpy as np
from scipy.linalg import expm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import bccsd_hubbard as bc


def fock_ops(nso):
    """annihilation matrices (Jordan-Wigner) for nso spin orbitals."""
    I, Zs = np.eye(2), np.diag([1.0, -1.0])
    a = np.array([[0, 1.0], [0, 0]])          # |1> -> |0>
    ops = []
    for p in range(nso):
        m = np.array([[1.0]])
        for q in range(nso):
            m = np.kron(m, Zs if q < p else (a if q == p else I))
        ops.append(m)
    return ops


def random_system(nso, rng):
    # diagonally dominant one-body part (a sensible reference), but with
    # sizeable off-diagonal elements so that f_ov, f_oo, f_vv != diagonal
    h = rng.normal(size=(nso, nso)) * 0.15
    h = 0.5 * (h + h.T) + np.diag(np.linspace(-2.0, 2.0, nso))
    V = rng.normal(size=(nso,) * 4) * 0.02
    V = V + V.transpose(2, 3, 0, 1) + V.transpose(1, 0, 3, 2) + V.transpose(3, 2, 1, 0)
    A = V - V.transpose(0, 1, 3, 2)           # antisym in last pair
    A = 0.5 * (A - A.transpose(1, 0, 2, 3))   # antisym in first pair
    A = A + A.transpose(2, 3, 0, 1)           # hermitian-like symmetry
    return h, A


def build_H(h, A, ops):
    nso = len(ops)
    cr = [o.T for o in ops]
    H = sum(h[p, q] * cr[p] @ ops[q] for p in range(nso) for q in range(nso))
    for p, q, r, s in itertools.product(range(nso), repeat=4):
        if abs(A[p, q, r, s]) > 1e-14:
            H = H + 0.25 * A[p, q, r, s] * cr[p] @ cr[q] @ ops[s] @ ops[r]
    return H


def exact_cc_check(nso, no, seed):
    rng = np.random.default_rng(seed)
    h, A = random_system(nso, rng)
    ops = fock_ops(nso)
    cr = [o.T for o in ops]
    H = build_H(h, A, ops)
    vac = np.zeros(2 ** nso); vac[0] = 1.0
    # reference: orbitals 0..no-1 occupied
    ref = vac.copy()
    for p in reversed(range(no)):
        ref = cr[p] @ ref
    Eref = ref @ H @ ref
    f = h + np.einsum('piqi->pq', A[:, :no, :, :no])
    res = bc.ccsd(f, A, no, tol=1e-12, max_cycle=500)
    assert res['converged']
    t1, t2 = res['t1'], res['t2']
    nv = nso - no
    T = np.zeros_like(H)
    for i in range(no):
        for a in range(nv):
            T += t1[i, a] * cr[no + a] @ ops[i]
    for i, j, a, b in itertools.product(range(no), range(no), range(nv), range(nv)):
        T += 0.25 * t2[i, j, a, b] * cr[no + a] @ cr[no + b] @ ops[j] @ ops[i]
    Hbar_ref = expm(-T) @ H @ expm(T) @ ref
    e = ref @ Hbar_ref - Eref
    # singles / doubles residuals
    r1 = max(abs((cr[no + a] @ ops[i] @ ref) @ Hbar_ref)
             for i in range(no) for a in range(nv))
    r2 = max(abs((cr[no + a] @ cr[no + b] @ ops[j] @ ops[i] @ ref) @ Hbar_ref)
             for i in range(no) for j in range(i) for a in range(nv) for b in range(a))
    fci = np.linalg.eigvalsh(H[np.ix_(*(2 * [np.abs(np.diag(sum(cr[p] @ ops[p] for p in range(nso))) - no) < 1e-9]))])[0]
    return e, res['e_corr'], r1, r2, Eref, fci


def test_against_fock_space():
    for nso, no in ((6, 2), (6, 3), (8, 4)):
        e, ec, r1, r2, Eref, fci = exact_cc_check(nso, no, seed=nso * 10 + no)
        print(f"nso={nso} no={no}: Ecorr(code)={ec:.10f} Ecorr(Fock)={e:.10f} "
              f"|r1|={r1:.1e} |r2|={r2:.1e}   (E_FCI-Eref={fci-Eref:.8f})")
        assert abs(e - ec) < 1e-8 and r1 < 1e-8 and r2 < 1e-8
        if no == 2:
            assert abs((Eref + ec) - fci) < 1e-8     # exact for 2 particles


def test_dimer():
    """2-site Hubbard, N=2, attractive/repulsive U: BCCSD vs exact diag."""
    for U in (-4.0, -1.0, 2.0, 6.0):
        h = bc.hubbard_hopping(1, 2)
        # exact: 2-site Hubbard singlet ground state (N=2): E = U/2 - sqrt(4t^2+U^2/4)
        # (our H has no -U/2 shift)  E0 = U/2 - sqrt(U^2/4 + 4)
        E0 = U / 2 - np.sqrt(U * U / 4 + 4.0)
        hfb = bc.run_hfb(h, U, 2)
        b = bc.BCCSD(hfb)
        r = b.solve(0.0)
        E = hfb['E'] + r['e_corr']
        print(f"U={U:5.1f}  E_HFB={hfb['E']:.8f} E_BCCSD={E:.10f} exact={E0:.10f}"
              f"  conv={hfb['converged']}")
        assert hfb['converged'] and abs(E - E0) < 1e-7


if __name__ == '__main__':
    test_against_fock_space()
    test_dimer()
    print("all tests passed")
