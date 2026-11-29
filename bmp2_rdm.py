#!/usr/bin/env python3
"""BMP2 density matrices (unrelaxed, Lambda = T Hylleraas/Lagrangian densities).

Same setting as bccsd_hubbard.BCCSD: particle-hole transformed Hubbard model,
HFB vacuum = Slater determinant of canonical QP orbitals (f = H - mu N Fock,
convention 'number', Dmu = 0).  With t_ijab = <ij||ab>/(e_i+e_j-e_a-e_b):

  1-RDM  (QP basis) : D = D_ref + gamma,
          gamma_ij = -1/2 sum t_ikab t_jkab ,  gamma_ab = +1/2 sum t_ijac t_ijbc
  2-RDM  (QP basis) : Gamma = antisym(D D) - antisym(gamma gamma) + lambda,
          lambda_ijab = lambda_abij = t_ijab   (cumulant, first order in t)
Energy:  E[Omega] = <H - mu N>  satisfies  E_H = E_HFB + Ec_BMP2 + mu*dN,
dN = <N> - N_HFB = Tr(Z gamma).  The H-mu N Lagrangian reproduces
Ec_BMP2 exactly in <Omega>; <H> differs by mu*dN because <N> is not conserved
by the (unrelaxed) BMP2 density -- exactly why CC needs Dmu.
Returns site/Nambu-basis D, kappa^2 = ||D[:n,n:]||^2 and the checks.
"""
import numpy as np
import bccsd_hubbard as bc


def bmp2_rdm(hfb):
    b = bc.BCCSD(hfb, 'number')
    no, n = b.no, b.no
    N2 = 2 * n
    f = b.base_fock(0.0)
    eps = np.diag(f)
    o, v = slice(0, no), slice(no, None)
    g = b.A_mo[o, o, v, v]
    D4 = (eps[o, None, None, None] + eps[None, o, None, None]
          - eps[None, None, v, None] - eps[None, None, None, v])
    t = g / D4
    ec = 0.25 * np.sum(g * t)
    gam = np.zeros((N2, N2))
    gam[o, o] = -0.5 * np.einsum('ikab,jkab->ij', t, t)
    gam[v, v] = 0.5 * np.einsum('ijac,ijbc->ab', t, t)
    Dref = np.zeros((N2, N2))
    Dref[o, o] = np.eye(no)
    D = Dref + gam
    C = hfb['C']
    D_site = C @ D @ C.T
    out = dict(Ec=ec, t=t, gamma_mo=gam, D_mo=D, D_site=D_site,
               kappa2=np.linalg.norm(D_site[:n, n:]) ** 2,
               N=n + np.sum(b.Z * D_site), dN=np.sum(b.Zmo * gam), mu=hfb['mu'])
    # ---- full-energy check with the explicit 2-RDM in the QP basis ----------
    def asym(X, Y):
        G = np.einsum('pr,qs->pqrs', X, Y)
        return G - G.transpose(0, 1, 3, 2)
    Gam = asym(D, D) - asym(gam, gam)
    lam = np.zeros((N2,) * 4)
    lam[o, o, v, v] = t
    lam[v, v, o, o] = t.transpose(2, 3, 0, 1)
    Gam = Gam + lam
    h_mo = b.h1_mo
    E_H = hfb['const'] + np.sum(h_mo * D) + 0.25 * np.sum(b.A_mo * Gam)
    E_O = E_H - hfb['mu'] * (n + np.sum(b.Zmo * D))
    E_O_ref = hfb['E'] - hfb['mu'] * hfb['N']
    out.update(E_H=E_H, E_Omega=E_O, E_HFB=hfb['E'],
               check_Omega=E_O - E_O_ref - ec,       # should be 0
               check_H=E_H - hfb['E'] - ec - hfb['mu'] * out['dN'])  # should be 0
    return out


if __name__ == '__main__':
    import os, sys, argparse
    import scan_bccsd_quack as sq
    p = argparse.ArgumentParser()
    p.add_argument('--lattice', choices=list(sq.LATT), required=True)
    p.add_argument('--work', required=True)
    p.add_argument('--save', help='npz file for the density of the last U')
    p.add_argument('U', type=float, nargs='+')
    a = p.parse_args()
    cfg = sq.LATT[a.lattice]
    sq.prepare(a.work, cfg['tmpl'])
    h = bc.hubbard_hopping(*cfg['L'])
    print(f"{'U/t':>6} {'Ec_BMP2':>13} {'N_HFB':>8} {'N_BMP2':>8} {'k2_HFB':>8} "
          f"{'k2_BMP2':>8} {'chk_Omega':>10} {'chk_H':>10}")
    for U in a.U:
        hb, _ = sq.run_quack(a.work, U)
        hfb = bc.hfb_from_quack(h, U, hb)
        r = bmp2_rdm(hfb)
        print(f"{U:6.2f} {r['Ec']:13.8f} {hfb['N']:8.4f} {r['N']:8.4f} "
              f"{hfb['kappa']**2:8.4f} {r['kappa2']:8.4f} "
              f"{r['check_Omega']:10.1e} {r['check_H']:10.1e}", flush=True)
    if a.save:
        np.savez(a.save, D_site=r['D_site'], D_mo=r['D_mo'], Ec=r['Ec'], mu=r['mu'])


# ==========================================================================
# Relaxed BMP2 density (orbital response of the HFB reference)
# ==========================================================================
# Lagrangian  L = E_ref + E2(kappa) + sum_ai z_ai f_ai(kappa),  f_ai = ov block of
# the Fock operator of Omega = H - mu N (HFB stationarity, f_ov = 0).
# z solves  Hf^T z = -dE2/dkappa  with Hf_{ai,bj} = d f_ai / d kappa_bj  (real
# rotations of the 2n ph-spin-orbitals, finite differences).  Densities:
#   D_rel = D_unrel + delta,  delta_ia = delta_ai = z_ai/2
#   Gamma_rel = Gamma_unrel + antisym(delta,Dref) + antisym(Dref,delta)
# E[Omega] is unchanged (the added term is z.f_ov = 0) but D_rel is the true
# response density: N_rel = -dE_Omega/dmu.
from scipy.linalg import expm


def _eval_rot(b, x):
    """MP2 energy (doubles, semicanonical) and ov Fock block with the orbitals
    rotated by exp(K), K_ai = x_ai (nv x no)."""
    no = b.no
    K = np.zeros((2 * no, 2 * no))
    K[no:, :no] = x
    K[:no, no:] = -x.T
    U = expm(K)
    Uo, Uv = U[:, :no], U[:, no:]
    Dp = Uo @ Uo.T
    h0 = b.h1_mo - b.hfb['mu'] * b.Zmo
    f = U.T @ (h0 + np.einsum('turs,us->tr', b.A_mo, Dp)) @ U
    g = np.einsum('turs,ti,uj,ra,sb->ijab', b.A_mo, Uo, Uo, Uv, Uv, optimize=True)
    eo, Co = np.linalg.eigh(f[:no, :no])
    ev, Cv = np.linalg.eigh(f[no:, no:])
    g = np.einsum('ijab,ik,jl,ac,bd->klcd', g, Co, Co, Cv, Cv, optimize=True)
    D4 = (eo[:, None, None, None] + eo[None, :, None, None]
          - ev[None, None, :, None] - ev[None, None, None, :])
    return 0.25 * np.sum(g * g / D4), f[no:, :no]


def bmp2_rdm_relaxed(hfb, step=1e-4, verbose=False):
    r = bmp2_rdm(hfb)
    b = bc.BCCSD(hfb, 'number')
    no = b.no
    nv = 2 * no - no
    nia = nv * no
    w = np.zeros(nia)
    Hf = np.zeros((nia, nia))
    for k in range(nia):
        x = np.zeros(nia)
        x[k] = step
        ep, fp = _eval_rot(b, x.reshape(nv, no))
        em, fm = _eval_rot(b, -x.reshape(nv, no))
        w[k] = (ep - em) / (2 * step)
        Hf[:, k] = ((fp - fm) / (2 * step)).ravel()
    ev = np.linalg.eigvalsh(0.5 * (Hf + Hf.T))
    z = np.linalg.lstsq(Hf.T, -w, rcond=1e-9)[0]
    resid = np.linalg.norm(Hf.T @ z + w)
    z = z.reshape(nv, no)
    delta = np.zeros((2 * no, 2 * no))
    delta[no:, :no] = 0.5 * z
    delta[:no, no:] = 0.5 * z.T
    D = r['D_mo'] + delta
    C = hfb['C']
    D_site = C @ D @ C.T
    # 2-RDM energy check (Omega and H)
    def asym(X, Y):
        G = np.einsum('pr,qs->pqrs', X, Y)
        return G - G.transpose(0, 1, 3, 2)
    Dref = np.zeros_like(D)
    Dref[:no, :no] = np.eye(no)
    gam = r['gamma_mo']
    t = r['t']
    N2 = 2 * no
    lam = np.zeros((N2,) * 4)
    lam[:no, :no, no:, no:] = t
    lam[no:, no:, :no, :no] = t.transpose(2, 3, 0, 1)
    Gam = asym(Dref + gam, Dref + gam) - asym(gam, gam) + lam \
        + asym(delta, Dref) + asym(Dref, delta)
    E_H = hfb['const'] + np.sum(b.h1_mo * D) + 0.25 * np.sum(b.A_mo * Gam)
    N_rel = no + np.sum(b.Zmo * D)
    E_O = E_H - hfb['mu'] * N_rel
    E_O_ref = hfb['E'] - hfb['mu'] * hfb['N']
    r.update(D_mo_rel=D, D_site_rel=D_site, kappa2_rel=np.linalg.norm(D_site[:no, no:]) ** 2,
             N_rel=N_rel, z=z, lag_resid=resid, hess_min_eig=np.sort(np.abs(ev))[:3],
             check_Omega_rel=E_O - E_O_ref - r['Ec'], E_H_rel=E_H)
    return r


def scf_fixed_mu(h, U, hfb, mu, tol=1e-12, maxit=500, mix=0.5):
    """Re-converge the HFB (python SCF, fixed mu) from the QuAcK density."""
    D = hfb['D']
    for it in range(maxit):
        new = bc.hfb_from_density(h, U, D, mu)
        dn = np.linalg.norm(new['D'] - D)
        D = (1 - mix) * D + mix * new['D']
        if dn < tol:
            break
    return bc.hfb_from_density(h, U, D, mu), dn


def omega_energy(h, U, hfb, mu):
    s, dn = scf_fixed_mu(h, U, hfb, mu)
    ec = bc.BCCSD(s, 'number')
    from_scan = None
    # BMP2 correlation energy at this (mu, HFB)
    b = ec
    f = b.base_fock(0.0)
    no = b.no
    eps = np.diag(f)
    o, v = slice(0, no), slice(no, None)
    g = b.A_mo[o, o, v, v]
    D4 = (eps[o, None, None, None] + eps[None, o, None, None]
          - eps[None, None, v, None] - eps[None, None, None, v])
    E2 = 0.25 * np.sum(g * g / D4)
    return s['E'] - mu * s['N'] + E2, dn
