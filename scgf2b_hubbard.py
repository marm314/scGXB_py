#!/usr/bin/env python

"""
scgf2b_hubbard.py -- fully self-consistent FINITE-TEMPERATURE second-order
Green's function (GF2) in the Nambu/Gorkov formalism (Bog. scGF2) for a
Hubbard lattice Hamiltonian read from an FCIDUMP-like file (see
hubbard_fcidump.py).

Structure: identical to scgwb_hubbard.py (finite-T Bog. scGW; same fixed BCS
reference, IR/sparse-sampling grids, joint DIIS, mu by brentq, restart
files, GM energy in IR-coefficient space), with ONLY the correlation
self-energy changed: the RPA screening step (Chi0, Wp, Sigma_c = G Wc) is
replaced by the second-order Gorkov self-energy (direct + exchange diagrams,
He/Hh/Ee/Eh blocks), exactly as scgf2_hubbard.py is scgw_hubbard.py with the
RPA step replaced by the bare-Coulomb second-order diagram.

The second-order Gorkov self-energy is a numpy port of QuAcK's GENERALIZED
(spin-orbital) routines Sigma_c_GGF2B_{he,eh,hh,ee}_prime{,2}
(Sigmac_AO_GGF2B_itau.f90), the ones behind the paper's Bog. scGF2 results
(Res_2_Gen_scGF2B -> scGGF2B_AO_itau_iw.f90). These eight einsums were
checked against the compiled Fortran routines on random input
(agreement ~1e-13). The spin-restricted Nambu blocks of this file
(he/hh/ee/eh, n x n each) are mapped to the generalized 4n x 4n Gorkov matrix
(order: up-particle, down-particle, up-hole, down-hole) with the SAME
convention as QuAcK's Gen_R/Gen_H_HFB construction in
R2G_scGF2B_AO_itau_iw.f90:
    G_gen[0,0]=G_gen[1,1]=he ; G_gen[2,2]=G_gen[3,3]=eh ;
    G_gen[0,3]=hh , G_gen[1,2]=-hh ; G_gen[3,0]=ee , G_gen[2,1]=-ee
and the restricted self-energy blocks are read back from the up/up (he, eh)
and up/down-hole (hh, ee) sub-blocks of the generalized result. The
antisymmetrized spin-orbital integrals are built exactly as in the Fortran:
db_ERI = sw_ERI(ijkl) - sw_ERI(ijlk), sw_ERI = aaaa/abab/baba/bbbb blocks.

G(-tau) is obtained from the fermionic antiperiodicity as +G(beta-tau)
(real-G(tau) convention of this file; same rule as scgf2_hubbard.py, whose
sign was fixed against PySCF's MP2 energy -- the Bogoliubov analogue is
checked in the validation notes in README.md).

Energy: E = E_HFB[D,kappa] + E_c^GM, E_c^GM = - Int dtau Tr{[Sigma_c(-i tau)
G(i tau)]^he} (he = upper-left block of the Gorkov matrix product; the
prefactor is the usual 1/2 of the GM functional times 2 for the two spin
channels), evaluated in IR-coefficient space as in scgwb_hubbard.py.

Dependencies:  pip install pyscf sparse-ir
"""

import argparse
import multiprocessing as mp
import os
import re
import numpy as np
from scipy.optimize import brentq
from pyscf import gto, scf, ao2mo
import sparse_ir


# =============================== parameters ================================
def parse_args():
    p = argparse.ArgumentParser(
        description="Finite-temperature Bog. scGF2 (Nambu/Gorkov GF2) for a "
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


mu_g = brentq(lambda m: 2 * _v2(m).sum() - nelec,
              eps0.min() - 20.0 * Delta_guess - 2.0, eps0.max() + 20.0 * Delta_guess + 2.0)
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


# ====== 2b. Spin-orbital antisymmetrized integrals + Gorkov GF2 sigma =======
def build_db_eri(eri_site):
    """db_ERI[i,j,k,l] = sw[i,j,k,l] - sw[i,j,l,k] on the 2n spin-orbital
    basis (up sites, then down sites), exactly as R2G_scGF2B_AO_itau_iw.f90."""
    m = 2 * n
    sw = np.zeros((m, m, m, m))
    u, d = slice(0, n), slice(n, m)
    sw[u, u, u, u] = eri_site
    sw[u, d, u, d] = eri_site
    sw[d, u, d, u] = eri_site
    sw[d, d, d, d] = eri_site
    return sw - sw.transpose(0, 1, 3, 2)


V_db = build_db_eri(eri)
M2 = 2 * n          # spin-orbitals
M4 = 4 * n          # generalized Gorkov dimension

# (einsum string, prefactor) -- numpy ports of Sigma_c_GGF2B_* (checked
# against the compiled Fortran to ~1e-13).
_EIN = {
    'he1': ('cd,fg,he,aecf,dgbh->ab',  0.5),
    'he2': ('cd,fh,ge,aecf,dgbh->ab', -1.0),
    'eh1': ('cd,fg,he,cfae,bhdg->ab',  0.5),
    'eh2': ('cd,eg,hf,cfae,bhdg->ab', -1.0),
    'hh1': ('cd,fh,ge,aecf,hbgd->ab', -1.0),
    'hh2': ('cd,fg,he,aecf,hbgd->ab',  0.5),
    'ee1': ('cd,eg,hf,cfae,gdhb->ab', -1.0),
    'ee2': ('cd,eh,gf,cfae,gdhb->ab',  0.5),
}


def _ein(key, G1, G2, G3):
    e, c = _EIN[key]
    return c * np.einsum(e, G1, G2, G3, V_db, V_db, optimize=True)


def restricted_to_gen(Gr):
    """(2n x 2n restricted Nambu [[he,hh],[ee,eh]]) -> (4n x 4n generalized)."""
    he, hh = Gr[:n, :n], Gr[:n, n:]
    ee, eh = Gr[n:, :n], Gr[n:, n:]
    Gg = np.zeros((M4, M4), complex)
    Gg[0:n, 0:n] = he
    Gg[n:2*n, n:2*n] = he
    Gg[2*n:3*n, 2*n:3*n] = eh
    Gg[3*n:4*n, 3*n:4*n] = eh
    Gg[0:n, 3*n:4*n] = hh
    Gg[n:2*n, 2*n:3*n] = -hh
    Gg[3*n:4*n, 0:n] = ee
    Gg[2*n:3*n, n:2*n] = -ee
    return Gg


def sigma_gorkov_gf2(Ga, Gb):
    """Second-order Gorkov self-energy Sigma_plus = S(G(+),G(+),G(-)) in the
    generalized 4n x 4n space (Ga = G(+tau) pattern, Gb = G(-tau) pattern),
    block assignment exactly as scGGF2B_AO_itau_iw.f90 (Sigma_c_plus)."""
    m = M2
    he_a, hh_a = Ga[0:m, 0:m], Ga[0:m, m:2*m]
    ee_a, eh_a = Ga[m:2*m, 0:m], Ga[m:2*m, m:2*m]
    he_b, ee_b = Gb[0:m, 0:m], Gb[m:2*m, 0:m]
    eh_b = Gb[m:2*m, m:2*m]
    S = np.zeros((2 * m, 2 * m), complex)
    S[0:m, 0:m] = _ein('he1', he_a, he_a, he_b) + _ein('he2', he_a, hh_a, ee_b)
    S[m:2*m, m:2*m] = _ein('eh1', eh_a, eh_a, eh_b) + _ein('eh2', eh_a, hh_a, ee_b)
    S[0:m, m:2*m] = _ein('hh1', hh_a, he_a, he_b) + _ein('hh2', hh_a, hh_a, ee_b)
    S[m:2*m, 0:m] = _ein('ee1', ee_a, he_a, he_b) + _ein('ee2', ee_a, hh_a, ee_b)
    return S


def gen_to_restricted(Sg):
    """4n x 4n generalized -> restricted 2n x 2n Nambu blocks (up/up for
    he, eh; up-particle/down-hole for hh; down-hole/up-particle for ee)."""
    Sr = np.zeros((nn, nn), complex)
    Sr[:n, :n] = Sg[0:n, 0:n]
    Sr[n:, n:] = Sg[2*n:3*n, 2*n:3*n]
    Sr[:n, n:] = Sg[0:n, 3*n:4*n]
    Sr[n:, :n] = Sg[3*n:4*n, 0:n]
    return Sr


def _sigma_worker(args):
    """Second-order Gorkov self-energy at one imaginary-time point (restricted blocks)."""
    Gt, Gtr = args
    return gen_to_restricted(sigma_gorkov_gf2(restricted_to_gen(Gt), restricted_to_gen(Gtr)))


NPROC = int(os.environ.get("SCGF2B_NPROC", os.cpu_count() or 1))
_POOL = mp.get_context("fork").Pool(NPROC) if NPROC > 1 else None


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
UF_tauFr = bF.u(BETA - tauF)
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
    GtFr = np.einsum('lt,lpq->tpq', UF_tauFr, cF); GtFr += G0_ao_tau(BETA - tauF)

    # ---- Sigma_c(tau_F): second-order Gorkov self-energy -----------------
    # Sigma_c(tau) = S[G(tau), G(tau), G(-tau)], with G(-tau) = +G(beta-tau)
    # (real-G(tau) convention, see module docstring).
    jobs = [(GtF[k], GtFr[k]) for k in range(len(tauF))]
    if _POOL is not None:
        Sc_t = np.array(_POOL.map(_sigma_worker, jobs, chunksize=1))
    else:
        Sc_t = np.array([_sigma_worker(j) for j in jobs])
    imag_max = np.max(np.abs(Sc_t.imag))
    Sc_t = Sc_t.real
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
    # per-iteration checkpoint (so an interrupted run can be restarted)
    if _args.restart:
        np.savez(_args.restart, P=P, Panom=Panom,
                 Sigma_c_re=Sigma_c_iw.real, Sigma_c_im=Sigma_c_iw.imag,
                 iwF_im=np.imag(iwF), beta=BETA, nelec=nelec, converged=False)
    converged = abs(E_tot - E_old) < E_TOL or dS < S_TOL
    if converged:
        print("Converged.")
        break
    E_old = E_tot
else:
    converged = False

print(f"\nBog. scGF2 total energy : {E_tot:.8f}")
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
