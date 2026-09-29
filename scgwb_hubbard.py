#!/usr/bin/env python

"""
scgwb_hubbard.py -- fully self-consistent FINITE-TEMPERATURE GW in the
Nambu/Gorkov formalism (scGWB) for a Hubbard lattice Hamiltonian read from
an FCIDUMP-like file (see hubbard_fcidump.py).

This is the finite-temperature counterpart of the T=0 real-frequency-
contour scGWB translated from QuAcK's Fortran (see
scgwb_hubbard_fortran_grids.py, which keeps that T=0/Gauss-Legendre-grid
version unchanged): same physics and same Nambu he/hh/ee/eh block
structure and sign_XoB convention, but now built on IR/sparse-sampling
Matsubara grids (sparse_ir), with Fermi-Dirac occupation instead of a
sharp T=0 cutoff, and using the exact (possibly signed) RI factorization
scgw_hubbard.py uses instead of the full vMAT tensor -- i.e. structured
exactly like scgw_hubbard.py (finite-T scGW), generalized to the 2n x 2n
Bogoliubov/Nambu space. See that file's docstring for the shared
IR-basis/DIIS/RI conventions; only what's genuinely different for the
Nambu case is documented below.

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

Chi0(tau_B)/Sigma_c(tau_F): built via the RI auxiliary index (P,Q), NOT
the bare vMAT tensor, using the SAME B_P/sign_P factorization
scgw_hubbard.py builds via ri_from_eri() -- (pq|rs) = sum_P sign_P
B_Ppq B_Prs. Every one of the 4 Nambu blocks reduces to a "sandwich"
Tr/matrix-product formula, DESPITE the underlying bare-vMAT index
patterns for hh/ee/eh genuinely differing from he's (Sigma_hh needs
(k+i)(l+j)-type packing where Sigma_ee needs (i+k)(j+l)-type packing,
etc.) -- this is because B_P is a SYMMETRIC matrix (B_Ppq=B_Pqp,
guaranteed by the ERI's bra/ket symmetry (ab|cd)=(ba|cd)=(ab|dc) for
real orbitals, which forces every nonzero-eigenvalue eigenvector of the
reshaped ERI matrix to be symmetric), and that symmetry absorbs exactly
the index reorderings that differ block-to-block:
  Pi_PQ(tau) = -2*{ Tr[B_P.G_he(tau).B_Q.G_he(beta-tau)]
                   + sign_XoB*Tr[B_P.G_hh(tau).B_Q.G_ee(beta-tau)] }
  Sigma_c_X[i,j](tau) = -coeff_X * sum_PQ Wc_PQ(tau) * (B_P.G_X(tau).B_Q)[i,j]
    X in {he,hh,ee,eh}; coeff_he=coeff_eh=1, coeff_hh=coeff_ee=sign_XoB
with Wc_PQ = Wp_PQ - v_PQ (v_PQ=sign_P*delta_PQ; correlation-only
screened interaction, matching scgw_hubbard.py's convention -- the
bare-v exchange is already in the static/Fock energy, so subtracting it
here avoids double-counting it in Sigma_c/Ec).

CORRECTION (see git history for the earlier, mistaken claim): this RI
rewrite does NOT fix a physics bug in the previous full-vMAT version.
There wasn't one. The earlier version DID observe that a specific raw
bare-pair-index Chi0[(p,q),(r,s)](tau) element, for off-diagonal (p!=q
or r!=s), fits to exactly zero under sparse_ir's bosonic basis (which
only spans functions even under tau->beta-tau, and that specific
element is genuinely, exactly odd) -- but this NEVER corrupted Wp/
Sigma_c/Ec, in the full-vMAT version either, because sparse_ir's fit()
acts identically and independently on every matrix entry along the tau
axis, and is therefore a LINEAR operation that commutes with any
tau-independent linear contraction -- including "Chi0 @ vMAT" (the old
full-vMAT sandwich) and the RI projection onto B_P used here. Verified
directly: building Wc from the OLD (fit the raw n^2 x n^2 Chi0, then
sandwich with the full vMAT) and NEW (RI-trace Pi_PQ, fit in the naux x
naux space) routes, for a small test Hamiltonian with a genuine
cross-site exchange-type integral (so B_P has real bond/off-diagonal
character, unlike pure on-site Hubbard's purely-diagonal B_P). The two
routes agree to ~1e-14 at every bosonic frequency tested -- i.e. this
RI implementation is a computational reorganization (and a genuine
efficiency win: the Chi0/Wp dimension drops from n^2 to naux), not a
correctness fix.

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

KNOWN LIMITATION #2: the default sign_xob=-1 (P^(-), the physically-
derived density-density polarizability) is RPA-unstable for a paired
(nonzero Panom) reference -- confirmed directly: on this file's own
U=-9 half-filled dimer test case (BCS-ansatz paired reference), the
default now blows up within ~5 iterations (Ec swings positive into the
double digits, IR-decay explodes) and crashes once brentq can no
longer bracket mu. All of this file's OWN prior validation (matching
the T=0 Fortran-translated file, matching scgw_hubbard.py at U=-2,
etc.) was done with sign_xob=+1 (P^(+)), which is RPA-stable for a
paired reference but is a different, non-physical choice (see the
--sign-xob help text). Fortran's own nested inner/outer loop, WITH the
chem_pot bisection actually enabled (chem_pot_scG=.true., disabled by
default in every reference driver -- see git history), was observed to
push through a similar initial instability to a converged answer for a
similar (dimer, sign_XoB=-1) case; this file's single joint DIIS loop
has not been given the same treatment and is not expected to survive
sign_xob=-1 on a paired reference without it. Use sign_xob=+1, or a
non-paired (CDW-type) reference, until this is addressed.

Dependencies:  pip install pyscf sparse-ir
"""

import argparse
import os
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
    p.add_argument("--sign-xob", dest="sign_xob", type=float, default=-1.0,
                   help="sign multiplying the anomalous (hh/ee) bubble and "
                        "self-energy blocks (default: -1.0 -- the P^(-) "
                        "convention, chi0(12)=-i[G_he(21)G_he(12) - "
                        "G_hh(21)G_ee(12)], the physically-derived density-"
                        "density polarizability from Wick's theorem. "
                        "+1.0 (P^(+)) is a different, non-physical choice "
                        "that happens to be RPA-stable for paired "
                        "references and restores the CDW/pairing "
                        "pseudospin degeneracy at the RPA level, at the "
                        "cost of mixing the charge and spin channels -- see "
                        "Mauricio's Hubbard-dimer notes, Sec. 13.")
    p.add_argument("--sigma", type=float, default=1.0,
                   help="pairing-channel coupling (Delta built from the "
                        "same bare interaction as J/K; default 1.0).")
    p.add_argument("--maxiter", type=int, default=200, help="max iterations.")
    p.add_argument("--etol", type=float, default=1e-8,
                   help="energy convergence threshold: the run is "
                        "considered converged once |E_tot - E_tot_prev| "
                        "drops below this (double precision), OR "
                        "|dSigma| < S_TOL (either alone is enough). "
                        "Default 1e-8.")
    p.add_argument("--restart", default=None,
                   help="path to a restart checkpoint (.npz). If the file "
                        "exists, warm-start (P, Panom, Sigma_c) from it "
                        "instead of cold-starting from the BCS-ansatz guess "
                        "-- e.g. run at U=-2.0 with --restart run.npz, then "
                        "run at U=-2.1 with the SAME --restart run.npz to "
                        "pick up where the first run left off (P/Panom are "
                        "in the site basis, portable across U; Sigma_c(iw) "
                        "is re-interpolated onto whatever Matsubara grid "
                        "the new run's beta/wmax produce -- no eigenbasis "
                        "rotation is needed since Sigma_c is already kept "
                        "in the AO/Nambu basis throughout this file). "
                        "Whether or not it existed, the file is OVERWRITTEN "
                        "at the end of this run with the current (P, Panom, "
                        "Sigma_c), so a chain of runs can each feed the "
                        "next.")
    return p.parse_args()


def _interp_sigma_c(Sc_old, iwF_old, iwF_new):
    """Re-interpolate a saved Sigma_c(iw) (shape (nw_old,nn,nn), AO/Nambu
    basis) from its own fermionic Matsubara grid onto a NEW grid --
    identical in spirit to scgw_hubbard.py's helper of the same name, see
    there for the rationale (linear interpolation per matrix element
    against Im(iwF) is plenty for a warm start)."""
    w_old = np.imag(iwF_old)
    w_new = np.imag(iwF_new)
    order = np.argsort(w_old)
    w_old_sorted = w_old[order]
    Sc_old_sorted = Sc_old[order]
    nn_ = Sc_old.shape[-1]
    out = np.empty((len(w_new), nn_, nn_), complex)
    for p in range(nn_):
        for q in range(nn_):
            out[:, p, q] = (np.interp(w_new, w_old_sorted, Sc_old_sorted[:, p, q].real)
                            + 1j * np.interp(w_new, w_old_sorted, Sc_old_sorted[:, p, q].imag))
    return out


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
E_TOL     = _args.etol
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


def ri_from_eri(eri, tol=1e-10):
    """Exact, possibly SIGNED RI factorization (pq|rs) = sum_P sign_P
    B_Ppq B_Prs. Identical to scgw_hubbard.py's -- see there for details."""
    n = eri.shape[0]
    M = eri.reshape(n * n, n * n)
    if not np.allclose(M, M.T, atol=1e-10):
        raise ValueError("ERI tensor is not symmetric under (pq)<->(rs)")
    w, v = np.linalg.eigh(M)
    keep = np.abs(w) > tol
    sign = np.sign(w[keep])
    Bflat = v[:, keep] * np.sqrt(np.abs(w[keep]))[None, :]
    return Bflat.T.reshape(int(keep.sum()), n, n), sign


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

# ============ 1b. Exact RI integrals B[P,p,q] (site basis, no AO->MO) =======
B, sign = ri_from_eri(eri)
naux = B.shape[0]
n_attr = int((sign < 0).sum())
print(f"RI:  naux = {naux}" +
      (f"  ({n_attr} attractive/signed auxiliary mode(s))" if n_attr else ""))


def veff_full(dm):
    """J[dm] - 1/2 K[dm] from the (possibly signed) RI factorization --
    identical to scgw_hubbard.py's/rhfb.py's veff()."""
    J = np.einsum('P,Ppq,P->pq', sign, B, np.einsum('Prs,rs->P', B, dm))
    K = np.einsum('P,Ppr,rs,Psq->pq', sign, B, dm, B, optimize=True)
    return J - 0.5 * K


def pairing_delta_full(panom):
    """Delta[i,j] = SIGMA * sum_P sign_P (B_P @ Panom @ B_P)[i,j] -- the
    SAME "sandwich" contraction pattern as the exchange term K in
    veff_full(), NOT the Hartree/J one: the bare-vMAT formula this
    replaces is Delta[i,j] = SIGMA*sum_kl Panom[k,l]*vMAT[i+k*n,j+l*n],
    and substituting vMAT[i+k*n,j+l*n]=sum_P sign_P B_P[i,k]*B_P[j,l]
    (B_P symmetric) gives sum_P sign_P*(B_P@Panom@B_P)[i,j] directly --
    the same structure K has, not J (verified by explicit derivation,
    not by analogy: the raw vMAT index pattern here is NOT the same as
    either J's or K's, but B_P's symmetry collapses it onto K's form)."""
    return SIGMA * np.einsum('P,Ppr,rs,Psq->pq', sign, B, panom, B, optimize=True)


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

E_rhfb = (np.einsum('pq,qp->', h1e, P0) + 0.5 * np.einsum('pq,qp->', veff_full(P0), P0)
          + np.einsum('pq,qp->', Panom0, Delta0) + core_energy)
print(f"RHFB total energy (BCS-ansatz mean-field reference) : {E_rhfb.real:.8f}")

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

if _args.restart and os.path.exists(_args.restart):
    ckpt = np.load(_args.restart)
    F = h1e + veff_full(ckpt["P"])
    Delta = pairing_delta_full(ckpt["Panom"])
    Sc_old = ckpt["Sigma_c_re"] + 1j * ckpt["Sigma_c_im"]
    Sigma_c_iw = _interp_sigma_c(Sc_old, ckpt["iwF_im"] * 1j, iwF)
    print(f"Restart: warm-started (P, Panom, Sigma_c) from {_args.restart} "
          f"(saved at nelec={float(ckpt['nelec']):.4g}, beta={float(ckpt['beta']):.4g}, "
          f"converged={bool(ckpt['converged'])}).")
elif _args.restart:
    print(f"Restart: {_args.restart} not found, cold-starting "
          f"(will be created at the end of this run).")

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

    # ---- Chi0(tau_B): Nambu he/hh/ee/eh polarizability bubble, RI ---------
    # Pi_PQ(tau) = -2*{Tr[B_P.G_he(tau).B_Q.G_he(beta-tau)]
    #                 + sign_XoB*Tr[B_P.G_hh(tau).B_Q.G_ee(beta-tau)]}
    G_he_t, G_hh_t = GtB[:, :n, :n], GtB[:, :n, n:]
    G_he_b, G_ee_b = GtBr[:, :n, :n], GtBr[:, n:, :n]
    T_he = np.einsum('Ppq,tqr->tPpr', B, G_he_t, optimize=True)
    T_hh = np.einsum('Ppq,tqr->tPpr', B, G_hh_t, optimize=True)
    Chi0_t = (-2.0) * (np.einsum('tPpr,Qrs,tsp->tPQ', T_he, B, G_he_b, optimize=True)
                       + SIGN_XOB * np.einsum('tPpr,Qrs,tsp->tPQ', T_hh, B, G_ee_b, optimize=True))
    Chi0_iv = swB.evaluate(stB.fit(Chi0_t, axis=0), axis=0).real

    # ---- screened interaction: W = (1-v.Chi0)^-1 v, Wc = W - v, RI (naux) -
    Vaux = np.diag(sign)
    Wc_iv = np.empty_like(Chi0_iv)
    Iaux = np.eye(naux)
    for k in range(Chi0_iv.shape[0]):
        try:
            W_k = np.linalg.solve(Iaux - Vaux @ Chi0_iv[k], Vaux)
        except np.linalg.LinAlgError:
            raise RuntimeError(
                "(1 - v.Chi0) is singular at a bosonic Matsubara point: a "
                "pairing/CDW-type RPA instability was hit."
            )
        Wc_iv[k] = W_k - Vaux
    Wc_tF = np.einsum('lt,lPQ->tPQ', UB_tauF, swB.fit(Wc_iv, axis=0).real)

    # ---- Sigma_c(tau_F): he/hh/ee/eh blocks, RI --------------------------
    # Sigma_c_X[i,j](tau) = -coeff_X * sum_PQ Wc_PQ(tau) * (B_P.G_X(tau).B_Q)[i,j]
    # X in {he,hh,ee,eh}; coeff_he=coeff_eh=1, coeff_hh=coeff_ee=sign_XoB.
    G_he_f, G_hh_f = GtF[:, :n, :n], GtF[:, :n, n:]
    G_ee_f, G_eh_f = GtF[:, n:, :n], GtF[:, n:, n:]
    Sc_t = np.zeros((len(tauF), nn, nn))

    def _sandwich(G_block):
        M = np.einsum('Ppq,tqr->tPpr', B, G_block, optimize=True)
        return np.einsum('tPpr,tPQ,Qrj->tpj', M, Wc_tF, B, optimize=True)

    Sc_t[:, :n, :n] = -_sandwich(G_he_f)
    Sc_t[:, :n, n:] = -SIGN_XOB * _sandwich(G_hh_f)
    Sc_t[:, n:, :n] = -SIGN_XOB * _sandwich(G_ee_f)
    Sc_t[:, n:, n:] = -_sandwich(G_eh_f)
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
    converged = abs(E_tot - E_old) < E_TOL or dS < S_TOL
    if converged:
        print("Converged.")
        break
    E_old = E_tot
else:
    converged = False

print(f"\nscGWB total energy : {E_tot:.8f}")
print(f"{ref_label} total energy  : {ref_E:.8f}")
print(f"GM correlation     : {Ec.real:.8f}")
print(f"Tr[P] (should be nelec={nelec}): {np.trace(P):.6f}")
n_occ = np.linalg.eigvalsh(P)[::-1]
print("nat-orb occupations, normal channel (top 8):",
      np.array2string(n_occ[:8], precision=4))

if _args.restart:
    np.savez(_args.restart, P=P, Panom=Panom,
             Sigma_c_re=Sigma_c_iw.real, Sigma_c_im=Sigma_c_iw.imag,
             iwF_im=np.imag(iwF), beta=BETA, nelec=nelec, converged=converged)
    print(f"Restart: saved (P, Panom, Sigma_c) to {_args.restart} "
          f"(converged={converged}).")

np.set_printoptions(precision=6, suppress=True, linewidth=200)
print(f"\nConverged normal density matrix in the site basis, 1 spin channel "
      f"(Tr = {0.5*np.trace(P):.6f}):")
print(0.5 * P)
print(f"\nConverged anomalous density matrix in the site basis "
      f"(||Panom|| = {np.linalg.norm(Panom):.6f}):")
print(Panom)
