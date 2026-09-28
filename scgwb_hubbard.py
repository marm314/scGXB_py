#!/usr/bin/env python

"""
scgwb_hubbard.py -- fully self-consistent FINITE-TEMPERATURE GW in the
Nambu/Gorkov formalism (scGWB) for a Hubbard lattice Hamiltonian read from
an FCIDUMP-like file (see hubbard_fcidump.py).

This is the finite-temperature counterpart of the T=0 real-frequency-
contour scGWB translated from QuAcK's Fortran (see
scgwb_hubbard_fortran_grids.py, which keeps that T=0/Gauss-Legendre-grid
version unchanged): same physics (full vMAT, no RI -- that comes later),
same Nambu he/hh/ee/eh block structure and sign_XoB convention, but now
built on IR/sparse-sampling Matsubara grids (sparse_ir), with Fermi-Dirac
occupation instead of a sharp T=0 cutoff -- i.e. structured exactly like
scgw_hubbard.py (finite-T scGW), generalized to the 2n x 2n Bogoliubov/
Nambu space. See that file's docstring for the shared IR-basis/DIIS
conventions; only what's genuinely different for the Nambu case is
documented below.

Reference (fixed) Green's function G0: built from a single BCS-ansatz
mean-field guess (F0, Delta0, mu0), diagonalized ONCE into 2n Bogoliubov
quasiparticle branches (w_ref, W_ref) -- exactly as scgw_hubbard.py fixes
its HF/core (eps, C) once and never rediagonalizes. The mean-field (F,
Delta) and Sigma_c(iw) are then BOTH updated jointly every iteration
(single self-consistency loop, joint DIIS), relative to that fixed
reference, via a Woodbury-style Dyson solve done in the quasiparticle
eigenbasis of the reference (where G0 is trivially diagonal) -- see
solve_dyson(). The chemical potential mu is solved by brentq every
iteration too (Tr[P]=nelec is a smooth function of mu at finite T, no
Fortran-style rescaling trick is needed).

R (Nambu generalized density): R_ao = R0_ao + dR, R0_ao = sum_k f(w_k)
|k><k| over ALL 2n quasiparticle branches (Fermi-Dirac, reduces to the
T=0 sharp cutoff -- fill only the n negative-energy branches -- as
beta->infinity), dR = -dG_ao(tau=beta^-) from the IR-fitted correlated
part of G. P = 2*R_ao[:n,:n], Panom = R_ao[:n,n:] (same convention as
the T=0 file and rhfb.py).

Chi0(tau_B)/Sigma_c(tau_F): the standard real-Matsubara generalization of
the T=0 file's validated he/hh/ee/eh block pattern. Sigma_c's index
pattern was checked directly against the T=0 file's validated pattern.
Chi0's overall sign/prefactor was pinned down against an INDEPENDENT,
convention-free reference: Mauricio's Hubbard-dimer notes (real-time,
T=0 Gorkov formalism) give the exact closed-form static (omega->0)
density-density polarizability for the s-wave-paired RHFB branch,
P^(+)_ij(0) = -(t^2/(2*eps_qp^3)) * nu_i*nu_j, nu=(1,-1) -- both the
T=0 Fortran-validated file AND this file's Chi0 (density-density block
only; the rest is multiplied by zero in vMAT for a pure on-site Hubbard
interaction, which has no cross-site two-body integrals, so it never
matters for Wp/Sigma_c here) now match that closed form exactly:
  Chi0[p+q*n,r+s*n](tau) = -2*{ G(tau)[q,s]*G(beta-tau)[r,p]
                               + sign_XoB*G(tau)[q,n+s]*G(beta-tau)[n+r,p] }
  Sigma_c_he[i,j](tau)     = -sum_kl G(tau)[k,l]      * Wc[k+i*n, j+l*n]
  Sigma_c_hh[i,n+j](tau)   = -sign_XoB*sum_kl G(tau)[k,n+l] * Wc[k+i*n, l+j*n]
  Sigma_c_ee[n+i,j](tau)   = -sign_XoB*sum_kl G(tau)[n+k,l] * Wc[i+k*n, j+l*n]
  Sigma_c_eh[n+i,n+j](tau) = -sum_kl G(tau)[n+k,n+l] * Wc[i+k*n, l+j*n]
with Wc = Wp - v (correlation-only screened interaction, matching
scgw_hubbard.py's convention -- the bare-v exchange is already in the
static/Fock energy, so subtracting it here avoids double-counting it in
Sigma_c/Ec).

Galitskii-Migdal energy: same IR-coefficient-space trick as
scgw_hubbard.py (Ec = -sum_l par_l Tr[cS_l . cG_l]), restricted to the
Nambu "first n rows of Sigma_c times first n columns of G" trace (the
same restriction validated in the T=0 file).

KNOWN LIMITATION #1: not yet cross-checked against a compiled finite-T
Fortran reference (unlike the T=0 file, which was validated bit-for-bit
against QuAcK's scGWB_AO_itau_iw.f90). The formulas above were derived
and cross-checked as described, and Tr[P]=nelec conservation + the
beta->large-value limit (should approach the T=0 file's converged
answer) are reasonable internal sanity checks to run before trusting
production numbers from this file.

KNOWN LIMITATION #2 (root-caused, NOT fixed here): Chi0(tau_B) is fit
with sparse_ir's BOSONIC basis/sampling (stB.fit/swB.evaluate), which
only represents functions that are EVEN under tau -> beta-tau. The bare
(non-RI) Chi0[(p,q),(r,s)](tau) built directly in the site-pair basis is
only guaranteed that symmetry for the DIAGONAL (density-density, p=q
and r=s) elements; for genuinely off-diagonal ("bond", p!=q or r!=s)
elements it instead satisfies the DIFFERENT relation
Chi0[(p,q),(r,s)](beta-tau) = Chi0[(s,r),(q,p)](tau) -- a relation
between two DISTINCT matrix elements, not a symmetry of one element by
itself. Those off-diagonal elements can have a genuine odd-under-
tau->beta-tau component (verified numerically: it is exactly
antisymmetric, not merely small), which stB.fit silently discards,
giving an incorrectly-exact-zero result for them at every bosonic
frequency, not just nu=0.
  This is HARMLESS for the pure on-site Hubbard interaction used so far:
vMAT there is nonzero ONLY at the fully-diagonal packed positions (no
cross-site two-body integrals), so Wp/Sigma_c/Ec never touch the broken
off-diagonal block anyway (verified: the diagonal block alone already
reproduces both the T=0 Fortran-validated file AND an independent
closed-form check -- Mauricio's Hubbard-dimer notes' static P^(+)_ij(0)
formula for the s-wave-paired branch -- exactly).
  It WOULD corrupt the physics for any Hamiltonian with nonzero cross-
site two-body integrals. The likely fix: switch from the bare vMAT
construction to the RI/auxiliary-index one scgw_hubbard.py uses,
Pi_PQ(tau) = -2*Tr[B_P G(tau) B_Q G(beta-tau)]. For real symmetric
B_P, B_Q, G(tau), a cyclic-trace argument gives
Tr[B_P G(tau) B_Q G(beta-tau)] = Tr[B_P G(beta-tau) B_Q G(tau)]
identically -- i.e. Pi_PQ(tau) = Pi_PQ(beta-tau) ALWAYS holds for the
trace-based RI construction, regardless of whether B_P/B_Q have any
"bond" (off-diagonal) character, unlike the bare pair-index element.
This is not yet implemented or verified for the Nambu anomalous
(hh/ee) term specifically (only argued for the normal/he-only trace
above) -- that piece still needs checking before relying on it.

Dependencies:  pip install pyscf sparse-ir
"""

import argparse
import re
import numpy as np
from scipy.optimize import brentq
from pyscf import gto, scf, ao2mo
import sparse_ir


# =============================== parameters ================================
def parse_args():
    p = argparse.ArgumentParser(
        description="Finite-temperature scGWB (Nambu/Gorkov GW) for a "
                    "lattice Hamiltonian read from an FCIDUMP-like file."
    )
    p.add_argument("fcidump", nargs="?", default="FCIDUMP",
                   help="FCIDUMP-like file to read (default: FCIDUMP).")
    p.add_argument("--nelec", type=float, default=None,
                   help="target number of electrons (default: NELEC from "
                        "the file).")
    p.add_argument("--beta", type=float, default=100.0,
                   help="inverse temperature, in units of 1/t (default: 100).")
    p.add_argument("--init", choices=["hf", "core"], default="hf",
                   help="how to build the guess orbitals (eps, C) the BCS "
                        "ansatz seed is built from: 'hf' converges RHF "
                        "first, 'core' just diagonalizes the bare one-body "
                        "Hamiltonian.")
    p.add_argument("--sign-xob", dest="sign_xob", type=float, default=1.0,
                   help="sign multiplying the anomalous (hh/ee) bubble and "
                        "self-energy blocks (default: +1.0).")
    p.add_argument("--sigma", type=float, default=1.0,
                   help="pairing-channel coupling (Delta built from the "
                        "same bare interaction as J/K; default 1.0).")
    p.add_argument("--maxiter", type=int, default=200, help="max iterations.")
    return p.parse_args()


_args = parse_args()
FCIDUMP_FILE = _args.fcidump
NELEC_TARGET = _args.nelec
BETA      = _args.beta
SIGN_XOB  = _args.sign_xob
SIGMA     = _args.sigma
IR_EPS    = 1e-8
WMAX_FACT = 3.0
MAXITER   = _args.maxiter
MIX       = 0.4
DIIS_MAX_HIST = 8
DIIS_WARMUP   = 3
E_TOL     = 1e-8
S_TOL     = 1e-6


# ======================== FCIDUMP-like file reader ==========================
def read_fcidump(filename):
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


def nearest_even(x):
    lo = 2 * int(np.floor(x / 2.0))
    hi = lo + 2
    return lo if (x - lo) <= (hi - x) else hi


# ================ 1. Lattice Hamiltonian and reference guess ================
norb, nelec_file, ms2, h1e, eri, core_energy = read_fcidump(FCIDUMP_FILE)
nelec = NELEC_TARGET if NELEC_TARGET is not None else nelec_file
n, nn = norb, 2 * norb

nelec_guess = nearest_even(nelec)
if (nelec_guess - ms2) % 2 != 0:
    raise ValueError(f"nelec_guess={nelec_guess} inconsistent with MS2={ms2}.")

nocc = nelec_guess // 2
if _args.init == "hf":
    mol = gto.M()
    mol.nelectron = nelec_guess
    mol.spin = ms2
    mol.incore_anyway = True
    mf = scf.RHF(mol)
    mf.get_hcore = lambda *a: h1e
    mf.get_ovlp = lambda *a: np.eye(n)
    mf._eri = ao2mo.restore(8, eri, n)
    mf.verbose = 0
    mf.kernel()
    eps0, C0 = mf.mo_energy, mf.mo_coeff
    ref_label, ref_E = "RHF", mf.e_tot
else:
    eps0, C0 = np.linalg.eigh(h1e)
    gamma_core = 2.0 * C0[:, :nocc] @ C0[:, :nocc].T
    ref_label = "Core-guess"
    ref_E = np.einsum('pq,qp->', h1e, gamma_core) + core_energy
print(f"{ref_label}: E = {ref_E:.8f} | nmo (sites) = {n}")

# ---- full (packed) interaction matrix, NO RI: vMAT[a+b*n,c+d*n]=(ab|cd) ----
vMAT = np.zeros((n * n, n * n))
for a in range(n):
    for b in range(n):
        for c in range(n):
            for d in range(n):
                vMAT[a + b * n, c + d * n] = eri[a, b, c, d]


def veff_full(dm):
    J = np.zeros((n, n)); K = np.zeros((n, n))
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


def fermi(x):
    return 0.5 * (1.0 - np.tanh(0.5 * BETA * x))


# ============ 2. BCS-ansatz guess for (P, Panom), builds the FIXED ==========
# ============    reference w_ref, W_ref (never rediagonalized again) ========
Delta_guess = eps0.max() - eps0.min()
mu_lo, mu_hi = eps0.min() - 2.0, eps0.max() + 2.0


def _v2(mu_):
    xi = eps0 - mu_
    E = np.sqrt(xi**2 + Delta_guess**2)
    return 0.5 * (1 - xi / E)


mu_g = brentq(lambda m: 2 * _v2(m).sum() - nelec, mu_lo, mu_hi)
v2 = _v2(mu_g)
xi = eps0 - mu_g
uv = 0.5 * Delta_guess / np.sqrt(xi**2 + Delta_guess**2)
P0 = 2 * (C0 * v2) @ C0.T
Panom0 = (C0 * uv) @ C0.T
F0 = h1e + veff_full(P0)
Delta0 = pairing_delta_full(Panom0)

H_ref = bogoliubov_matrix(F0, Delta0, mu_g)
w_ref, W_ref = np.linalg.eigh(H_ref)
print(f"BCS guess: Delta_guess = {Delta_guess:.4f} | mu_guess = {mu_g:+.4f} | "
      f"quasiparticle spread = [{w_ref.min():.4f}, {w_ref.max():.4f}]")

Sz = np.diag([1.0] * n + [-1.0] * n)


# ================= 3. IR bases and sparse sampling grids ===================
wmax = WMAX_FACT * (w_ref.max() - w_ref.min())
bset = sparse_ir.FiniteTempBasisSet(BETA, wmax, eps=IR_EPS)
bF, bB = bset.basis_f, bset.basis_b
stF, swF = bset.smpl_tau_f, bset.smpl_wn_f
stB, swB = bset.smpl_tau_b, bset.smpl_wn_b
tauF, tauB = stF.sampling_points, stB.sampling_points
iwF = 1j * np.pi * swF.sampling_points / BETA
UF_tauF = bF.u(tauF)
UF_tauB = bF.u(tauB)
UF_tauBr = bF.u(BETA - tauB)
UF_beta = bF.u(np.array([BETA]))[:, 0]
UB_tauF = bB.u(tauF)
tt = BETA * np.array([0.17, 0.29, 0.41])
num, den = bF.u(BETA - tt), bF.u(tt)
par = np.array([np.round(num[l, np.argmax(abs(den[l]))] / den[l, np.argmax(abs(den[l]))])
               for l in range(bF.size)])
assert np.all(np.abs(par) == 1.0)
print(f"IR:  Lambda = {BETA*wmax:.0f} | L_F = {bF.size} | L_B = {bB.size}")


# ========================= 4. building blocks ==============================
def g0_tau(w, tau):
    """Diagonal (quasiparticle-basis) reference G0(tau) = -[1-f(w)] e^{-w tau},
    tau in [0,beta], stable for either sign of w -- same trick as
    scgw_hubbard.py's g_hf_tau."""
    t = np.asarray(tau)[:, None]
    return -np.exp(-w * t - np.logaddexp(0.0, -BETA * w))


def G0_ao_tau(tau):
    """Full 2n x 2n Nambu reference G0(tau), AO/site basis."""
    gk = g0_tau(w_ref, tau)                              # (ntau, nn)
    return np.einsum('tk,Pk,Qk->tPQ', gk, W_ref, W_ref)


f_ref = fermi(w_ref)
R0_ao = np.einsum('k,Pk,Qk->PQ', f_ref, W_ref, W_ref)     # fixed reference R


def solve_dyson(mu, F_cur, Delta_cur, Sigma_c_iw):
    """dG(iw) on the fermionic sampling frequencies, via a Woodbury-style
    Dyson update done in the FIXED quasiparticle eigenbasis of H_ref (where
    G0 is diagonal) -- generalizes scgw_hubbard.py's solve_dyson to the
    2n x 2n Nambu space. mu enters only through dH (it does not act as a
    uniform shift of w_ref here, since mu couples via -mu*Sz, which does
    NOT commute with H_ref once there is pairing) -- the Woodbury solve is
    still exact, not an approximation, for any mu."""
    H_cur = bogoliubov_matrix(F_cur, Delta_cur, mu)
    dH_ao = H_cur - H_ref
    dH_qp = W_ref.T @ dH_ao @ W_ref
    Sc_qp = np.einsum('pi,fpq,qj->fij', W_ref, Sigma_c_iw, W_ref)
    g0 = 1.0 / (iwF[:, None] - w_ref[None, :])            # (nw, nn)
    dG_qp = np.empty((len(iwF), nn, nn), complex)
    I = np.eye(nn)
    for k in range(len(iwF)):
        M = dH_qp + Sc_qp[k]
        G0M = g0[k][:, None] * M
        dG_qp[k] = np.linalg.solve(I - G0M, G0M * g0[k][None, :])
    return np.einsum('pi,fij,qj->fpq', W_ref, dG_qp, W_ref)


def dG_coeffs_and_dR(dG_iw):
    cF = swF.fit(dG_iw, axis=0).real
    dR = -1.0 * np.einsum('l,lpq->pq', UF_beta, cF)
    return cF, dR


def nelec_of_mu(mu, F_cur, Delta_cur, Sigma_c_iw):
    _, dR = dG_coeffs_and_dR(solve_dyson(mu, F_cur, Delta_cur, Sigma_c_iw))
    return 2.0 * (R0_ao + dR)[:n, :n].trace()


def diis_step(hist_vecs, hist_errs, current, raw, mix=MIX, max_hist=DIIS_MAX_HIST):
    err = raw - current
    hist_vecs.append(raw.copy())
    hist_errs.append(err.copy())
    if len(hist_vecs) > max_hist:
        hist_vecs.pop(0); hist_errs.pop(0)
    m = len(hist_vecs)
    if m < 2:
        return (1 - mix) * current + mix * raw
    Bm = np.empty((m + 1, m + 1))
    for i in range(m):
        for j in range(m):
            Bm[i, j] = np.dot(hist_errs[i], hist_errs[j])
    Bm[:m, m] = -1.0; Bm[m, :m] = -1.0; Bm[m, m] = 0.0
    rhs = np.zeros(m + 1); rhs[m] = -1.0
    try:
        c = np.linalg.solve(Bm, rhs)[:m]
    except np.linalg.LinAlgError:
        return (1 - mix) * current + mix * raw
    return sum(c[i] * hist_vecs[i] for i in range(m))


# ========================= 5. self-consistency loop ========================
F, Delta = F0.copy(), Delta0.copy()
Sigma_c_iw = np.zeros((len(iwF), nn, nn), complex)
diis_hist_vecs, diis_hist_errs = [], []
E_old = ref_E
idx = np.arange(nn)

for it in range(1, MAXITER + 1):
    # ---- chemical potential: Tr[P] = nelec (smooth at finite T) -----------
    mu = brentq(lambda m: nelec_of_mu(m, F, Delta, Sigma_c_iw) - nelec,
                mu_lo, mu_hi, xtol=1e-11)
    dG_iw = solve_dyson(mu, F, Delta, Sigma_c_iw)
    cF, dR = dG_coeffs_and_dR(dG_iw)
    R_ao = R0_ao + dR
    P, Panom = 2.0 * R_ao[:n, :n], R_ao[:n, n:]

    # ---- static (Hartree + exchange + pairing) raw update -----------------
    F_raw = h1e + veff_full(P)
    Delta_raw = pairing_delta_full(Panom)

    # ---- G on the tau grids: G = G0 + dG -----------------------------------
    GtF = np.einsum('lt,lpq->tpq', UF_tauF, cF); GtF += G0_ao_tau(tauF)
    GtB = np.einsum('lt,lpq->tpq', UF_tauB, cF); GtB += G0_ao_tau(tauB)
    GtBr = np.einsum('lt,lpq->tpq', UF_tauBr, cF); GtBr += G0_ao_tau(BETA - tauB)

    # ---- Chi0(tau_B): Nambu he/hh/ee/eh polarizability bubble --------------
    Chi0_t = np.zeros((len(tauB), n * n, n * n))
    for k in range(len(tauB)):
        Gt, Gb = GtB[k], GtBr[k]
        for p in range(n):
            for q in range(n):
                for r in range(n):
                    for s in range(n):
                        val = Gt[q, s] * Gb[r, p] + SIGN_XOB * Gt[q, n + s] * Gb[n + r, p]
                        Chi0_t[k, p + q * n, r + s * n] += -2.0 * val
    Chi0_iv = swB.evaluate(stB.fit(Chi0_t, axis=0), axis=0).real

    # ---- screened interaction: Wp = v(1-Chi0.v)^-1 Chi0 v + v, full vMAT --
    Wc_iv = np.empty_like(Chi0_iv)
    Iaux = np.eye(n * n)
    for k in range(Chi0_iv.shape[0]):
        A = Iaux - Chi0_iv[k] @ vMAT
        try:
            X = np.linalg.solve(A, Chi0_iv[k] @ vMAT)
        except np.linalg.LinAlgError:
            raise RuntimeError(
                "(1 - Chi0.v) is singular at a bosonic Matsubara point: a "
                "pairing/CDW-type RPA instability was hit."
            )
        Wc_iv[k] = vMAT @ X                                  # Wc = Wp - v
    Wc_tF = np.einsum('lt,lPQ->tPQ', UB_tauF, swB.fit(Wc_iv, axis=0).real)

    # ---- Sigma_c(tau_F): he/hh/ee/eh blocks, Sigma_c = -G.Wc --------------
    Sc_t = np.zeros((len(tauF), nn, nn))
    for k in range(len(tauF)):
        Gt, Wc = GtF[k], Wc_tF[k]
        for i in range(n):
            for j in range(n):
                for kk in range(n):
                    for l in range(n):
                        Sc_t[k, i, j] -= Gt[kk, l] * Wc[kk + i * n, j + l * n]
                        Sc_t[k, i, n + j] -= SIGN_XOB * Gt[kk, n + l] * Wc[kk + i * n, l + j * n]
                        Sc_t[k, n + i, j] -= SIGN_XOB * Gt[n + kk, l] * Wc[i + kk * n, j + l * n]
                        Sc_t[k, n + i, n + j] -= Gt[n + kk, n + l] * Wc[i + kk * n, l + j * n]
    cS = stF.fit(Sc_t, axis=0)
    Sigma_c_iw_new = swF.evaluate(cS, axis=0)
    dS = np.max(np.abs(Sigma_c_iw_new - Sigma_c_iw))

    # ---- joint DIIS extrapolation of (F, Delta, Sigma_c_iw) ----------------
    n1, n2, n3 = F.size, Delta.size, Sigma_c_iw.size
    current_vec = np.concatenate([F.ravel(), Delta.ravel(),
                                   Sigma_c_iw.real.ravel(), Sigma_c_iw.imag.ravel()])
    raw_vec = np.concatenate([F_raw.ravel(), Delta_raw.ravel(),
                               Sigma_c_iw_new.real.ravel(), Sigma_c_iw_new.imag.ravel()])
    if it <= DIIS_WARMUP:
        new_vec = (1 - MIX) * current_vec + MIX * raw_vec
    else:
        new_vec = diis_step(diis_hist_vecs, diis_hist_errs, current_vec, raw_vec)
    F = new_vec[:n1].reshape(F.shape)
    Delta = new_vec[n1:n1 + n2].reshape(Delta.shape)
    Sigma_c_iw = (new_vec[n1 + n2:n1 + n2 + n3]
                  + 1j * new_vec[n1 + n2 + n3:]).reshape(Sigma_c_iw.shape)

    # ---- Galitskii-Migdal energy (IR-coefficient trace trick) -------------
    cG = stF.fit(GtF, axis=0)
    Ec = -np.einsum('l,lpq,lqp->', par, cS[:, :n, :], cG[:, :, :n])

    E_static = (np.einsum('pq,qp->', h1e, P) + 0.5 * np.einsum('pq,qp->', veff_full(P), P)
                + np.einsum('pq,qp->', Panom, Delta_raw) + core_energy)
    E_tot = E_static + Ec.real

    decay = np.max(np.abs(cF[-1])) / max(np.max(np.abs(cF[0])), 1e-300)
    print(f"it {it:3d}  E = {E_tot:.8f}  Ec = {Ec.real:.6f}  mu = {mu:+.4f}  "
          f"Tr[P] = {np.trace(P):.6f}  ||Panom|| = {np.linalg.norm(Panom):.4e}  "
          f"|dSigma| = {dS:.2e}  IR-decay = {decay:.1e}")
    if abs(E_tot - E_old) < E_TOL and dS < S_TOL:
        print("Converged.")
        break
    E_old = E_tot

print(f"\nscGWB total energy : {E_tot:.8f}")
print(f"{ref_label} total energy  : {ref_E:.8f}")
print(f"GM correlation     : {Ec.real:.8f}")
print(f"Tr[P] (should be nelec={nelec}): {np.trace(P):.6f}")

np.set_printoptions(precision=6, suppress=True, linewidth=200)
print(f"\nConverged normal density matrix in the site basis, 1 spin channel "
      f"(Tr = {0.5*np.trace(P):.6f}):")
print(0.5 * P)
print(f"\nConverged anomalous density matrix in the site basis "
      f"(||Panom|| = {np.linalg.norm(Panom):.6f}):")
print(Panom)
