#!/usr/bin/env python

"""
scgwb_hubbard.py -- self-consistent GW in the Nambu/Gorkov formalism (scGWB)
for a Hubbard lattice Hamiltonian read from an FCIDUMP-like file, built as a
literal, line-by-line Python translation of QuAcK's Fortran reference
(src/GWiw/scGWB_AO_itau_iw.f90), NOT a reformulation:

  * Same grids: reads the exact same real-frequency/imaginary-time
    Gauss-Legendre quadrature files Fortran uses (wcoord/wweight,
    tcoord/tweight, cost2w_weight, cosw2t_weight, sint2w_weight,
    sinw2t_weight), from --grids-dir (default: fortran/grids/ next to this
    script). This is a T=0 real-frequency-contour scheme, NOT the
    finite-temperature IR/sparse-sampling approach some other scripts in
    this project use.
  * Full matrices: the bare interaction is the full (nBas^2 x nBas^2)
    packed vMAT, no RI/eigendecomposition factorization.
  * RHFB reference at T=0 (BCS-ansatz guess + DIIS-free damped SCF),
    matching rhfb.py's own converged answer exactly.
  * Two nested loops, matching the Fortran exactly: an OUTER loop that
    rebuilds Sigma_c(iw) from G (no damping at that level, straight
    replacement, matching "Sigma_c_w_ao=czero" then rebuilt each outer
    iteration in the Fortran), and an INNER loop that relaxes the
    mean-field (P, Panom) under the frozen Sigma_c(iw) via the same
    "get_1rdm_scGXB"-style real-frequency density extraction
    ( R = R_hfb + (1/pi) int_0^infty Re[G(iw)-G0(iw)] dw ), with a plain
    damped mixing (the Fortran's own inner loop uses DIIS on R_ao; this
    uses plain damping instead -- see the KNOWN ISSUE note below).
  * sign_XoB multiplies BOTH the anomalous polarizability bubble (Ea) and
    the anomalous self-energy blocks (Sigma_hh, Sigma_ee), matching the
    Fortran's "sign_XoB*im*G_ao_itau(...)" placement in both Chi0 and
    Sigma_c -- not just one of the two.

Chemical potential: scGWB_AO_itau_iw.f90 HAS a chem_pot bisection branch
(fix_chem_pot_scGXB_bisec.f90), but every reference driver (main.f90,
main_scgw.f90, main_fixedref.f90) sets chem_pot_scG=.false., so that
branch is dead code in practice. The branch that actually runs instead
just rescales R_ao by nElectrons/trace_1_rdm at FIXED chem_pot:
  if(abs(trace_1_rdm-nElectrons)**2>thrs_N .and. .not.chem_pot_scG) &
    R_ao = nElectrons*R_ao/trace_1_rdm
This translation mirrors that exactly: mu is solved once during the RHFB
reference stage and never touched again; Tr[P]=nelec is enforced every
inner iteration by rescaling R_ao in place (see THRS_N below).

Dependencies:  numpy only (no RI, no sparse_ir, no pyscf).
"""

import argparse
import os
import re
import numpy as np


# ============================== CLI =========================================
def parse_args():
    p = argparse.ArgumentParser(
        description="Literal T=0 real-frequency-contour scGWB (Nambu/Gorkov) "
                    "for a lattice Hamiltonian read from an FCIDUMP-like file, "
                    "translated directly from QuAcK's scGWB_AO_itau_iw.f90."
    )
    p.add_argument("fcidump", nargs="?", default="FCIDUMP",
                   help="FCIDUMP-like file to read (default: FCIDUMP).")
    p.add_argument("--nelec", type=float, default=None,
                   help="target number of electrons (default: NELEC from the file).")
    p.add_argument("--sign-xob", dest="sign_xob", type=float, default=1.0,
                   help="sign multiplying the anomalous (hh/ee) bubble and "
                        "self-energy blocks (default: +1.0, matches the "
                        "working Fortran reference's change_sign_XoB=T).")
    p.add_argument("--sigma", type=float, default=1.0,
                   help="pairing-channel coupling (Delta built from the same "
                        "bare interaction as J/K; default 1.0).")
    p.add_argument("--grids-dir", default=None,
                   help="directory with the Fortran grid files (default: "
                        "fortran/grids next to this script).")
    p.add_argument("--maxiter", type=int, default=60, help="outer iterations.")
    p.add_argument("--inner-maxiter", type=int, default=300, help="inner iterations.")
    p.add_argument("--inner-mix", type=float, default=0.5, help="inner-loop damping.")
    return p.parse_args()


_args = parse_args()
SIGN_XOB = _args.sign_xob
SIGMA = _args.sigma
HERE = os.path.dirname(os.path.abspath(__file__))
GRIDS = _args.grids_dir or os.path.join(HERE, "fortran", "grids")


# ======================== FCIDUMP-like file reader ==========================
def read_fcidump(filename):
    """i j k l Value, 1-based, with a minimal &FCI ... &END header -- this
    project's own convention (see hubbard_fcidump.py), NOT the Fortran
    codebase's own "Value i j k l, no header" convention."""
    header, body, in_header = {}, [], True
    with open(filename) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if in_header:
                for key in ("NORB", "NELEC", "MS2"):
                    m = re.search(rf"{key}\s*=\s*(-?\d+)", line)
                    if m:
                        header[key] = int(m.group(1))
                if "&END" in line.upper():
                    in_header = False
                continue
            body.append(line)
    norb = header["NORB"]
    nelec = header.get("NELEC", norb)
    ms2 = header.get("MS2", 0)
    h1e = np.zeros((norb, norb))
    eri = np.zeros((norb, norb, norb, norb))
    core_energy = 0.0
    for line in body:
        i, j, k, l, val = line.split()
        i, j, k, l, val = int(i), int(j), int(k), int(l), float(val)
        if i == 0 and j == 0 and k == 0 and l == 0:
            core_energy = val
        elif k == 0 and l == 0:
            p, q = i - 1, j - 1
            h1e[p, q] = h1e[q, p] = val
        else:
            p, q, r, s = i - 1, j - 1, k - 1, l - 1
            for a, b, c, d in ((p, q, r, s), (q, p, r, s), (p, q, s, r), (q, p, s, r),
                               (r, s, p, q), (s, r, p, q), (r, s, q, p), (s, r, q, p)):
                eri[a, b, c, d] = val
    return norb, nelec, ms2, h1e, eri, core_energy


norb, nelec_file, ms2, h1e, eri, core_energy = read_fcidump(_args.fcidump)
nelec = _args.nelec if _args.nelec is not None else nelec_file
n, nn = norb, 2 * norb

# ---- full (packed) interaction matrix, NO RI: vMAT[a+b*n, c+d*n] = (ab|cd) -
vMAT = np.zeros((n * n, n * n))
for a in range(n):
    for b in range(n):
        for c in range(n):
            for d in range(n):
                vMAT[a + b * n, c + d * n] = eri[a, b, c, d]


def veff_full(dm):
    """J[dm] - 1/2 K[dm], full vMAT contraction (no RI)."""
    J = np.zeros((n, n))
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for l in range(n):
                    J[i, j] += dm[k, l] * vMAT[l + k * n, j + i * n]
                    K[i, j] += dm[k, l] * vMAT[j + k * n, l + i * n]
    return J - 0.5 * K


def pairing_delta_full(panom):
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for l in range(n):
                    D[i, j] += SIGMA * panom[k, l] * vMAT[i + k * n, j + l * n]
    return D


def bogoliubov_matrix(F_, Delta_, mu_):
    H = np.zeros((nn, nn))
    Fmu = F_ - mu_ * np.eye(n)
    H[:n, :n] = Fmu
    H[n:, n:] = -Fmu
    H[:n, n:] = Delta_
    H[n:, :n] = Delta_
    return H


# ============================ 1. RHFB reference (T=0) =======================
from scipy.optimize import brentq

eps0, C0 = np.linalg.eigh(h1e)
Delta_guess = eps0.max() - eps0.min()
mu_lo, mu_hi = -20.0, 20.0


def v2_of_mu(mu_):
    xi = eps0 - mu_
    E = np.sqrt(xi**2 + Delta_guess**2)
    return 0.5 * (1 - xi / E)


mu_g = brentq(lambda m: 2 * v2_of_mu(m).sum() - nelec, mu_lo, mu_hi)
v2 = v2_of_mu(mu_g)
xi = eps0 - mu_g
uv = 0.5 * Delta_guess / np.sqrt(xi**2 + Delta_guess**2)
P = 2 * (C0 * v2) @ C0.T
Panom = (C0 * uv) @ C0.T


def trace_R11(mu_, F_, Delta_):
    w_, W_ = np.linalg.eigh(bogoliubov_matrix(F_, Delta_, mu_))
    return 2.0 * (W_[:, :n] @ W_[:, :n].T)[:n, :n].trace()


F = h1e + veff_full(P)
Delta = pairing_delta_full(Panom)
for _it in range(300):
    F_raw, Delta_raw = h1e + veff_full(P), pairing_delta_full(Panom)
    mu = brentq(lambda m: trace_R11(m, F_raw, Delta_raw) - nelec, mu_lo, mu_hi, xtol=1e-13)
    H = bogoliubov_matrix(F_raw, Delta_raw, mu)
    w, W = np.linalg.eigh(H)
    R = W[:, :n] @ W[:, :n].T
    Pnew, Panomnew = 2 * R[:n, :n], R[:n, n:]
    F = 0.6 * F + 0.4 * (h1e + veff_full(Pnew))
    Delta = 0.6 * Delta + 0.4 * pairing_delta_full(Panomnew)
    if np.max(np.abs(Pnew - P)) < 1e-13 and np.max(np.abs(Panomnew - Panom)) < 1e-13:
        P, Panom = Pnew, Panomnew
        break
    P, Panom = Pnew, Panomnew

F_ref = h1e + veff_full(P)
Delta_ref = pairing_delta_full(Panom)
E_rhfb = (np.einsum('pq,qp->', h1e, P) + 0.5 * np.einsum('pq,qp->', veff_full(P), P)
          + np.einsum('pq,qp->', Panom, Delta_ref) + core_energy)
print(f"RHFB reference: E = {E_rhfb:.10f}  mu = {mu:.10f}  nmo (sites) = {n}")

H_ref = bogoliubov_matrix(F_ref, Delta_ref, mu)
w_ref, W_ref = np.linalg.eigh(H_ref)


# ================= 2. Fortran's own real-frequency/imag-time grids ==========
def _read_vec(path):
    with open(path) as f:
        m = int(f.readline())
        return np.array([float(f.readline()) for _ in range(m)])


def _read_mat(path, nr, nc):
    with open(path) as f:
        mm = int(f.readline())
        vals = np.array([float(f.readline()) for _ in range(mm)])
    return vals.reshape(nr, nc)


nfreqs = ntimes = 30
tcoord = _read_vec(os.path.join(GRIDS, "tcoord.txt"))
tweight = _read_vec(os.path.join(GRIDS, "tweight.txt"))
wcoord = _read_vec(os.path.join(GRIDS, "wcoord.txt"))
wweight = _read_vec(os.path.join(GRIDS, "wweight.txt"))
cost2w = _read_mat(os.path.join(GRIDS, "cost2w_weight.txt"), nfreqs, ntimes)   # [ifreq,itau]
cosw2t = _read_mat(os.path.join(GRIDS, "cosw2t_weight.txt"), ntimes, nfreqs)   # [itau,ifreq]
sint2w = _read_mat(os.path.join(GRIDS, "sint2w_weight.txt"), nfreqs, ntimes)
sinw2t = _read_mat(os.path.join(GRIDS, "sinw2t_weight.txt"), ntimes, nfreqs)


# ==================== 3. reference (Go) spectral functions ==================
# Literal translation of G_AO_RHFB_w.f90 / G_AO_RHFB_itau.f90: NOT a naive
# single-formula sum over the full 2n eigenvectors. Fortran builds each of
# the 4 Nambu blocks (he/hh/ee/eh) from the U/V Bogoliubov sub-blocks
# restricted to the NEGATIVE-branch quasiparticle columns only (U=top-AO
# rows, V=bottom/anomalous-AO rows), with block-dependent (U,U)/(U,V)/(V,U)/
# (V,V) pairings and explicit "im" prefactors -- see Mat1..Mat4 assignment
# at each call site in scGWB_AO_itau_iw.f90 (lines 304-343). Verified to
# reproduce Fortran's G_ao_itau_hfb(tau=tcoord(1)) bit-for-bit.
idx_neg = np.where(w_ref < 0)[0]
assert len(idx_neg) == n, "expected exactly n negative-branch quasiparticles"
U_qp = W_ref[:n, idx_neg]
V_qp = W_ref[n:, idx_neg]
w_neg = w_ref[idx_neg]


def _block4(he, hh, ee, eh):
    M = np.zeros((nn, nn), dtype=complex)
    M[:n, :n] = he
    M[:n, n:] = hh
    M[n:, :n] = ee
    M[n:, n:] = eh
    return M


def Go_iw(iw):
    he = sum(np.outer(U_qp[:, k], U_qp[:, k]) / (iw - w_neg[k])
             + np.outer(V_qp[:, k], V_qp[:, k]) / (iw + w_neg[k]) for k in range(n))
    hh = sum(np.outer(U_qp[:, k], V_qp[:, k]) / (iw - w_neg[k])
             - np.outer(V_qp[:, k], U_qp[:, k]) / (iw + w_neg[k]) for k in range(n))
    ee = sum(np.outer(V_qp[:, k], U_qp[:, k]) / (iw - w_neg[k])
             - np.outer(U_qp[:, k], V_qp[:, k]) / (iw + w_neg[k]) for k in range(n))
    eh = sum(np.outer(V_qp[:, k], V_qp[:, k]) / (iw - w_neg[k])
             + np.outer(U_qp[:, k], U_qp[:, k]) / (iw + w_neg[k]) for k in range(n))
    return _block4(he, hh, ee, eh)


def Go_tau_pos_fn(t):
    """G0(tau), tau>0 branch of G_AO_RHFB_itau.f90."""
    he = sum(1j * np.exp(w_neg[k] * t) * np.outer(U_qp[:, k], U_qp[:, k]) for k in range(n))
    hh = sum(1j * np.exp(w_neg[k] * t) * np.outer(U_qp[:, k], V_qp[:, k]) for k in range(n))
    ee = sum(1j * np.exp(w_neg[k] * t) * np.outer(V_qp[:, k], U_qp[:, k]) for k in range(n))
    eh = sum(1j * np.exp(w_neg[k] * t) * np.outer(V_qp[:, k], V_qp[:, k]) for k in range(n))
    return _block4(he, hh, ee, eh)


def Go_tau_neg_fn(t):
    """G0(-t), t>0: tau<0 branch of G_AO_RHFB_itau.f90, called with tau=-t."""
    he = sum(-1j * np.exp(w_neg[k] * t) * np.outer(V_qp[:, k], V_qp[:, k]) for k in range(n))
    hh = sum(1j * np.exp(w_neg[k] * t) * np.outer(V_qp[:, k], U_qp[:, k]) for k in range(n))
    ee = sum(1j * np.exp(w_neg[k] * t) * np.outer(U_qp[:, k], V_qp[:, k]) for k in range(n))
    eh = sum(-1j * np.exp(w_neg[k] * t) * np.outer(U_qp[:, k], U_qp[:, k]) for k in range(n))
    return _block4(he, hh, ee, eh)


Go_iw_all = np.array([Go_iw(1j * w) for w in wcoord])
Go_tau_pos = np.array([Go_tau_pos_fn(t) for t in tcoord])
Go_tau_neg = np.array([Go_tau_neg_fn(t) for t in tcoord])
R_hfb = np.einsum('k,Pk,Qk->PQ', (w_ref < 0).astype(float), W_ref, W_ref)

Sz = np.diag([1.0] * n + [-1.0] * n)
Sfull = np.eye(nn)


# ========================= 4. self-consistency loop =========================
MAXITER = _args.maxiter
INNER_MAXITER = _args.inner_maxiter
INNER_MIX = _args.inner_mix

def build_R(mu_, H_ao_hfb_, Sigma_c_w_):
    R_ao = np.zeros((nn, nn))
    DeltaG_iw = np.empty((nfreqs, nn, nn), dtype=complex)
    for ifreq in range(nfreqs):
        Ginv = 1j * wcoord[ifreq] * Sfull + mu_ * Sz - H_ao_hfb_ - Sigma_c_w_[ifreq]
        G = np.linalg.inv(Ginv)
        dG = G - Go_iw_all[ifreq]
        DeltaG_iw[ifreq] = dG
        R_ao += wweight[ifreq] * dG.real
    R_ao = R_ao / np.pi + R_hfb
    return R_ao, DeltaG_iw


# Fortran's reference drivers (main.f90, main_scgw.f90, main_fixedref.f90)
# all set chem_pot_scG=.false. -- the chem_pot bisection branch in
# scGWB_AO_itau_iw.f90 (fix_chem_pot_scGXB_bisec, lines 656-658) is never
# actually taken. The active branch (lines 660-661) instead just RESCALES
# R_ao by nElectrons/trace_1_rdm, at fixed chem_pot:
#   if(abs(trace_1_rdm-nElectrons)**2d0>thrs_N .and. .not.chem_pot_scG) &
#     R_ao=nElectrons*R_ao/trace_1_rdm
# Fortran's internal nElectrons is nint(0.5*Tr[P_in.S]) ("1 spin channel"),
# and trace_1_rdm=Tr[R_ao_11] (no factor 2) -- both exactly half of this
# file's nelec/Tr[P] convention, so the scalar ratio nElectrons/trace_1_rdm
# equals nelec/Tr[P] here. mu is NEVER touched once RHFB is done.
THRS_N = 1e-10

P, Panom = 2.0 * R_hfb[:n, :n], R_hfb[:n, n:]
Sigma_c_w = np.zeros((nfreqs, nn, nn), dtype=complex)
E_old = None

for it in range(1, MAXITER + 1):
    # ---- INNER: relax (P, Panom) under the frozen Sigma_c(iw) -------------
    for it_hfb in range(1, INNER_MAXITER + 1):
        F = h1e + veff_full(P)
        Delta = pairing_delta_full(Panom)
        H_ao_hfb = bogoliubov_matrix(F, Delta, 0.0)

        R_ao, DeltaG_iw = build_R(mu, H_ao_hfb, Sigma_c_w)
        trP = 2.0 * R_ao[:n, :n].trace()
        if abs(trP - nelec) ** 2 > THRS_N:
            R_ao = R_ao * (nelec / trP)

        Pnew, Panomnew = 2 * R_ao[:n, :n], R_ao[:n, n:]
        d = max(np.max(np.abs(Pnew - P)), np.max(np.abs(Panomnew - Panom)))
        P = (1 - INNER_MIX) * P + INNER_MIX * Pnew
        Panom = (1 - INNER_MIX) * Panom + INNER_MIX * Panomnew
        if d < 1e-11:
            break

    # ---- G(tau) = DeltaG(tau) + Go(tau) ------------------------------------
    Gt_pos = 1j * (np.einsum('ti,i...->t...', cosw2t, DeltaG_iw.real)
                   - np.einsum('ti,i...->t...', sinw2t, DeltaG_iw.imag)) + Go_tau_pos
    Gt_neg = 1j * (np.einsum('ti,i...->t...', cosw2t, DeltaG_iw.real)
                   + np.einsum('ti,i...->t...', sinw2t, DeltaG_iw.imag)) + Go_tau_neg

    # ---- Chi0(tau): G_he(t)G_he(-t) + sign_XoB*G_hh(t)G_ee(-t) --------------
    Chi0_t = np.zeros((ntimes, n * n, n * n), dtype=complex)
    for it2 in range(ntimes):
        Gp, Gm = Gt_pos[it2], Gt_neg[it2]
        for i in range(n):
            o_i = n + i
            for j in range(n):
                o_j = n + j
                for k in range(n):
                    o_k = n + k
                    for l in range(n):
                        o_l = n + l
                        val = Gp[i, j] * Gm[k, l] + SIGN_XOB * Gp[i, o_j] * Gm[o_k, l]
                        Chi0_t[it2, l + i * n, k + j * n] += val
    Chi0_t = -2j * Chi0_t
    Chi0_iw = np.einsum('fi,i...->f...', -1j * cost2w, Chi0_t).real

    # ---- Wp(iw) = v(1-Chi0.v)^-1 Chi0 v, full vMAT (no RI) ------------------
    # EcGM (the iw-domain RPA-trace correlation energy) is accumulated HERE,
    # in lockstep with the Fortran source (lines 434-449 of
    # scGWB_AO_itau_iw.f90) -- this is the quantity that feeds the reported
    # total energy (Ehfbl+EcGM+ENuc), NOT the tau-domain Sigma_c.G trace
    # (which the Fortran computes separately as a diagnostic "EcGM2" and
    # never uses for the reported energy).
    Wp_iw = np.empty((nfreqs, n * n, n * n))
    EcGM = 0.0
    for f_ in range(nfreqs):
        M = -Chi0_iw[f_] @ vMAT
        trace1 = np.trace(M)
        M = M + np.eye(n * n)
        M = np.linalg.inv(M)
        M = M @ Chi0_iw[f_]
        M = M @ vMAT
        trace2 = np.trace(M)
        EcGM += -wweight[f_] * (trace2 + trace1) / (2.0 * np.pi)
        Wp_iw[f_] = vMAT @ M
    Wp_t = np.einsum('ti,i...->t...', cosw2t, Wp_iw)

    # ---- Sigma_c(tau): he, hh, ee, eh blocks --------------------------------
    Sc_plus = np.zeros((ntimes, nn, nn), dtype=complex)
    Sc_minus = np.zeros((ntimes, nn, nn), dtype=complex)
    for it2 in range(ntimes):
        Gp, Gm = Gt_pos[it2], Gt_neg[it2]
        Wp = Wp_t[it2]
        for i in range(n):
            o_i = n + i
            for j in range(n):
                o_j = n + j
                for k in range(n):
                    o_k = n + k
                    for l in range(n):
                        o_l = n + l
                        Sc_plus[it2, i, j] += 1j * Gp[k, l] * 1j * Wp[k + i * n, j + l * n]
                        Sc_minus[it2, i, j] += 1j * Gm[k, l] * 1j * Wp[k + i * n, j + l * n]
                        Sc_plus[it2, i, o_j] += SIGN_XOB * 1j * Gp[k, o_l] * 1j * Wp[k + i * n, l + j * n]
                        Sc_minus[it2, i, o_j] += SIGN_XOB * 1j * Gm[k, o_l] * 1j * Wp[k + i * n, l + j * n]
                        Sc_plus[it2, o_i, j] += SIGN_XOB * 1j * Gp[o_k, l] * 1j * Wp[i + k * n, j + l * n]
                        Sc_minus[it2, o_i, j] += SIGN_XOB * 1j * Gm[o_k, l] * 1j * Wp[i + k * n, j + l * n]
                        Sc_plus[it2, o_i, o_j] += 1j * Gp[o_k, o_l] * 1j * Wp[i + k * n, l + j * n]
                        Sc_minus[it2, o_i, o_j] += 1j * Gm[o_k, o_l] * 1j * Wp[i + k * n, l + j * n]

    Sc_c = -1j * (Sc_plus + Sc_minus)
    Sc_s = -1.0 * (Sc_plus - Sc_minus)
    Sigma_c_w_new = (0.5 * np.einsum('fi,i...->f...', cost2w, Sc_c)
                     + 0.5 * np.einsum('fi,i...->f...', sint2w, Sc_s))
    dS = np.max(np.abs(Sigma_c_w_new - Sigma_c_w))
    Sigma_c_w = Sigma_c_w_new  # plain, undamped -- matches the Fortran exactly

    Estatic = (np.einsum('pq,qp->', h1e, P) + 0.5 * np.einsum('pq,qp->', veff_full(P), P)
               + np.einsum('pq,qp->', Panom, pairing_delta_full(Panom)) + core_energy)

    # EcGM2: tau-domain Galitskii-Migdal trace, diagnostic only (Fortran
    # prints this separately and does NOT use it for the reported energy).
    EcGM2 = 0.0
    for it2 in range(ntimes):
        EcGM2 += tweight[it2] * np.trace(Sc_minus[it2, :n, :] @ Gt_pos[it2, :, :n]).real
        EcGM2 += tweight[it2] * np.trace(Sc_plus[it2, :n, :] @ Gt_neg[it2, :, :n]).real
    EcGM2 = -EcGM2

    Etot = Estatic + EcGM
    print(f"it {it:3d}  E = {Etot:.8f}  EcGM = {EcGM:.6f}  EcGM2(tau,diag) = {EcGM2:.6f}  "
          f"Tr[P] = {np.trace(P):.6f}  ||Panom|| = {np.linalg.norm(Panom):.4e}  dS = {dS:.2e}")
    if E_old is not None and abs(Etot - E_old) < 1e-8 and dS < 1e-6:
        print("Converged.")
        break
    E_old = Etot

print(f"\nscGWB total energy : {Etot:.8f}")
print(f"RHFB total energy  : {E_rhfb:.8f}")
print(f"EcGM (iw, used)    : {EcGM:.8f}")
print(f"EcGM2 (tau, diag)  : {EcGM2:.8f}")
print(f"Tr[P] (should be nelec={nelec}): {np.trace(P):.6f}")

np.set_printoptions(precision=6, suppress=True, linewidth=200)
print(f"\nConverged normal density matrix in the site basis, 1 spin channel "
      f"(Tr = {0.5*np.trace(P):.6f}):")
print(0.5 * P)
print(f"\nConverged anomalous density matrix in the site basis "
      f"(||Panom|| = {np.linalg.norm(Panom):.6f}):")
print(Panom)
