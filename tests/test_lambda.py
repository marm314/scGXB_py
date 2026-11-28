#!/usr/bin/env python3
"""Lambda equations / one-body response of CCSD vs finite differences."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bccsd_hubbard as bc
import bccsd_lambda as bl
from test_bccsd import random_system


def setup(nso, no, seed):
    rng = np.random.default_rng(seed)
    h, A = random_system(nso, rng)
    f = h + np.einsum('piqi->pq', A[:, :no, :, :no])
    return rng, h, A, f


def test_numerators():
    nso, no = 10, 4
    rng, h, A, f = setup(nso, no, 3)
    nv = nso - no
    t1 = rng.normal(size=(no, nv)) * 0.1
    t2 = rng.normal(size=(no, no, nv, nv)) * 0.1
    t2 = t2 - t2.transpose(1, 0, 2, 3); t2 = t2 - t2.transpose(0, 1, 3, 2)
    B = bl.blocks(A, no)
    o, v = slice(0, no), slice(no, None)
    n1, n2 = bl.cc_numerators(t1, t2, f[o, v], f[o, o], f[v, v], B)
    u1, u2 = bc.cc_residual_update(t1, t2, f, A, no)
    eo, ev = np.diag(f)[:no], np.diag(f)[no:]
    D1 = eo[:, None] - ev[None, :]
    D2 = eo[:, None, None, None] + eo[None, :, None, None] - ev[None, None, :, None] - ev[None, None, None, :]
    e1, e2 = abs(n1 / D1 - u1).max(), abs(n2 / D2 - u2).max()
    print(f"numerators vs cc_residual_update: {e1:.1e} {e2:.1e}")
    assert e1 < 1e-12 and e2 < 1e-12


def test_response():
    for nso, no in ((8, 3), (10, 4)):
        rng, h, A, f = setup(nso, no, 5 + nso)
        res = bc.ccsd(f, A, no, tol=1e-13)
        assert res['converged']
        lam = bl.solve_lambda(res['t1'], res['t2'], f, A, no, tol=1e-11)
        assert lam['converged'], lam['iterations']
        X = rng.normal(size=(nso, nso)); X = 0.5 * (X + X.T)
        hh = 1e-5
        ep = bc.ccsd(f + hh * X, A, no, tol=1e-13)['e_corr']
        em = bc.ccsd(f - hh * X, A, no, tol=1e-13)['e_corr']
        fd = (ep - em) / (2 * hh)
        an = bl.one_body_response(lam, X, no)
        print(f"nso={nso} no={no}: dEcorr/dX  Lambda={an:.10f}  FD={fd:.10f}  diff={abs(an-fd):.1e} "
              f"(Lambda its {lam['iterations']})")
        assert abs(an - fd) < 1e-7


if __name__ == '__main__':
    test_numerators()
    test_response()
    print("lambda tests passed")


def sym_A(nso, rng, scale=0.05):
    """random A with the symmetries of an antisymmetrised real ERI."""
    G = rng.normal(size=(nso,) * 4) * scale
    X = G - G.transpose(1, 0, 2, 3) - G.transpose(0, 1, 3, 2) + G.transpose(1, 0, 3, 2)
    return X + X.transpose(2, 3, 0, 1)


def test_rdm2():
    for nso, no in ((8, 3), (8, 4)):
        rng, h, A, f = setup(nso, no, 11 + no)
        res = bc.ccsd(f, A, no, tol=1e-13)
        lam = bl.solve_lambda(res['t1'], res['t2'], f, A, no, tol=1e-11)
        rc, gc, L = bl.rdm2_mo(res['t1'], res['t2'], lam, f, A, no)
        r0, g0 = bl.rdm_ref(no, nso)
        rho, gam = r0 + rc, g0 + gc
        # energy identity: Etot = E_ref + Ecorr
        Eref = np.trace(h[:no, :no]) + 0.5 * np.einsum('ijij->', A[:no, :no, :no, :no])
        E1 = bl.energy_from_rdms(h, A, rho, gam)
        print(f"nso={nso} no={no}: E(RDMs)={E1:.10f}  E_ref+Ecorr={Eref+res['e_corr']:.10f}  "
              f"diff={abs(E1-Eref-res['e_corr']):.1e}")
        assert abs(E1 - Eref - res['e_corr']) < 1e-8
        # symmetries of Gamma
        assert abs(gam + gam.transpose(1, 0, 2, 3)).max() < 1e-12
        assert abs(gam - gam.transpose(2, 3, 0, 1)).max() < 1e-12
        # FD of Etot wrt a symmetric change of A  and of h
        dA = sym_A(nso, rng)
        hh = 1e-5
        def Etot(h_, A_):
            f_ = h_ + np.einsum('piqi->pq', A_[:, :no, :, :no])
            E_ref = np.trace(h_[:no, :no]) + 0.5 * np.einsum('ijij->', A_[:no, :no, :no, :no])
            return E_ref + bc.ccsd(f_, A_, no, tol=1e-13)['e_corr']
        fdA = (Etot(h, A + hh * dA) - Etot(h, A - hh * dA)) / (2 * hh)
        anA = 0.25 * np.sum(dA * gam)
        X = rng.normal(size=(nso, nso)); X = 0.5 * (X + X.T)
        fdh = (Etot(h + hh * X, A) - Etot(h - hh * X, A)) / (2 * hh)
        anh = np.sum(X * rho)
        print(f"   dE/dA: Gamma={anA:.9f} FD={fdA:.9f} | dE/dh: rho={anh:.9f} FD={fdh:.9f}")
        assert abs(anA - fdA) < 1e-7 and abs(anh - fdh) < 1e-7


if __name__ == '__main__':
    test_rdm2()
    print("rdm2 tests passed")
