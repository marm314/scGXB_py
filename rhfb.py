#!/usr/bin/env python

"""
rhfb.py -- restricted Hartree-Fock-Bogoliubov (RHFB) for the 2D Hubbard
model, read from an FCIDUMP-like file (see hubbard_fcidump.py).

This shares its FCIDUMP reader, custom-Hamiltonian RHF/core guess, exact
(possibly signed) RI factorization, --nelec/--init CLI, and DIIS-with-
warm-up mixing scheme with scgw_hubbard.py -- see that file's docstring
for the shared conventions. Guidelines followed: Mauricio's RHFB.f90
(QuAcK, src/HF/RHFB.f90). Two things done differently from that reference,
by request:
  * mu is found with scipy.brentq on a fixed bracket built from the guess
    orbital energies (eps.min()-2, eps.max()+2), exactly like
    scgw_hubbard.py's mu root-find -- not the hand-rolled bisection +
    finite-difference-Newton scheme in fix_chem_pot.f90.
  * the initial guess is NOT built from thermal (Fermi-Dirac) smearing.
    It uses the analytic BCS ansatz for an assumed constant gap
    Delta_guess = eps.max()-eps.min() (the full bandwidth of the guess
    orbitals): v_i^2 = 0.5*(1 - xi_i/E_i), u_i*v_i = 0.5*Delta_guess/E_i,
    xi_i = eps_i-mu_guess, E_i = sqrt(xi_i^2+Delta_guess^2), with mu_guess
    solved (again via brentq) so that Tr[2*v^2] = nelec. This was checked
    numerically (see git history) to give every orbital a genuinely
    fractional occupation and a sizeable pairing amplitude, for both
    signs of U -- unlike a naive smearing temperature or Delta_guess~|U|,
    which leaves the band-edge orbitals essentially un-fractional.

A third --init option, 'uniform', skips diagonalization for the guess
entirely and distributes nelec homogeneously over every site instead
(same P_ii, same nonzero Panom_ii everywhere) -- a manifestly
translationally-symmetric starting point, for filling regimes where the
hf/core guess is itself already an arbitrary symmetry-broken choice (see
the README's note on nelec=16, exact half filling, for this lattice).

Algorithm (T=0 HFB, in the site basis directly -- our lattice "AO" basis
already has S=I, so unlike RHFB.f90 there is no orthogonalization (X)
machinery needed at all):
  0) Guess P, Panom -- BCS ansatz (hf/core) or uniform occupation, above.
  1) Build F = h1e + veff(P) [J-K/2, signed RI] and Delta = SIGMA *
     [same RI contraction as J, fed Panom instead of P].
  2) DIIS-mix (with a short warm-up) the raw (F,Delta) against the
     previous accepted (F,Delta) -- same scheme as scgw_hubbard.py's
     (dF,Sigma_c) mixing.
  3) Build the 2n x 2n Bogoliubov matrix
         H_HFB = [[F-mu, Delta ], [Delta, -(F-mu)]]
     and diagonalize it; mu is adjusted (brentq) so that the trace of
     the lowest-n-eigenvector block R_11 equals nelec/2 exactly (T=0:
     "fill the n negative-energy quasiparticle states").
  4) Extract P = 2*R_11, Panom = R_12 from the resulting R and repeat
     until the raw (F,Delta) update and the total energy stop changing.

Dependencies:  pip install pyscf

FCIDUMP-like file format: see scgw_hubbard.py's docstring (same reader).
"""

import argparse
import re
import numpy as np
from scipy.optimize import brentq
from pyscf import gto, scf, ao2mo

SIGMA = 1.0   # pairing-channel coupling (Delta built from the same bare
              # interaction as J/K; QuAcK's RHFB.f90 default, read_options.f90)

# =============================== parameters ================================
def parse_args():
    p = argparse.ArgumentParser(
        description="Restricted HFB for a lattice Hamiltonian read from an "
                    "FCIDUMP-like file (see hubbard_fcidump.py)."
    )
    p.add_argument("fcidump", nargs="?", default="FCIDUMP",
                   help="FCIDUMP-like file to read (default: FCIDUMP).")
    p.add_argument("--nelec", type=float, default=None,
                   help="target number of electrons for the RHFB run "
                        "(default: NELEC from the file). May be fractional "
                        "or odd -- Tr[P] is driven to exactly this value "
                        "every iteration via the mu root-find, but the "
                        "initial guess (RHF or core diagonalization, see "
                        "--init) needs an even integer occupation, so it "
                        "is built at the nearest even integer to this "
                        "value (ties, e.g. an odd integer input, round "
                        "down).")
    p.add_argument("--init", choices=["hf", "core", "uniform"], default="hf",
                   help="how to build the guess P, Panom (see module "
                        "docstring): 'hf' (default) converges RHF first, "
                        "then seeds P/Panom from a BCS ansatz on its "
                        "orbitals; 'core' does the same but from the bare "
                        "one-body (hopping) Hamiltonian's eigenstates, "
                        "skipping RHF entirely; 'uniform' skips any "
                        "diagonalization for the guess altogether and "
                        "distributes nelec homogeneously over every site "
                        "(same P_ii, same Panom_ii everywhere) -- a "
                        "manifestly translationally-symmetric starting "
                        "point, useful at highly degenerate fillings (e.g. "
                        "half filling) where the hf/core guess is itself "
                        "already an arbitrary symmetry-broken choice among "
                        "several equally-valid degenerate orbitals.")
    return p.parse_args()

_args = parse_args()
FCIDUMP_FILE = _args.fcidump
NELEC_TARGET = _args.nelec
MAXITER   = 200
MIX       = 0.4            # fallback damped mixing of (F, Delta) used only
                           # until DIIS has enough history (below)
DIIS_MAX_HIST = 8
DIIS_WARMUP   = 3          # see scgw_hubbard.py -- avoids early DIIS overshoot
E_TOL     = 1e-10
S_TOL     = 1e-8           # T=0 HFB has no IR/sampling noise floor, so this
                           # can be tighter than scgw_hubbard.py's S_TOL


# ======================== FCIDUMP-like file reader ==========================
def read_fcidump(filename):
    """Parse an FCIDUMP-like lattice file (see module docstring) into
    (norb, nelec, ms2, h1e, eri, core_energy). Identical to
    scgw_hubbard.py's reader."""
    header = {}
    body = []
    in_header = True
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

    if "NORB" not in header:
        raise ValueError(f"{filename}: could not find NORB in the header")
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
            for a, b, c, d in ((p, q, r, s), (q, p, r, s),
                               (p, q, s, r), (q, p, s, r),
                               (r, s, p, q), (s, r, p, q),
                               (r, s, q, p), (s, r, q, p)):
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
    """Nearest even integer to x; an exact tie rounds down."""
    lo = 2 * int(np.floor(x / 2.0))
    hi = lo + 2
    return lo if (x - lo) <= (hi - x) else hi


# ================ 1. Lattice Hamiltonian and guess orbitals =================
norb, nelec_file, ms2, h1e, eri_ao, core_energy = read_fcidump(FCIDUMP_FILE)

nelec = NELEC_TARGET if NELEC_TARGET is not None else nelec_file
if nelec != nelec_file:
    print(f"Electron count: overriding file NELEC={nelec_file} -> "
          f"running RHFB at nelec={nelec}")

nelec_guess = nearest_even(nelec)
if (nelec_guess - ms2) % 2 != 0:
    raise ValueError(f"nelec_guess={nelec_guess} (nearest even integer to "
                      f"the requested nelec={nelec}) is inconsistent with "
                      f"MS2={ms2} from the file; pass a different --nelec "
                      f"or edit the file's MS2.")
if nelec_guess != nelec:
    print(f"Initial guess (--init {_args.init}): built at the nearest even "
          f"integer nelec_guess={nelec_guess} (requested nelec={nelec}); "
          f"the RHFB loop itself still targets nelec={nelec} exactly.")

n, nocc = norb, nelec_guess // 2

if _args.init == "hf":
    mol = gto.M()
    mol.nelectron = nelec_guess
    mol.spin = ms2
    mol.incore_anyway = True

    mf = scf.RHF(mol)
    mf.get_hcore = lambda *args: h1e
    mf.get_ovlp  = lambda *args: np.eye(norb)
    mf._eri      = ao2mo.restore(8, eri_ao, norb)
    mf.verbose = 0
    mf.kernel()

    C, eps = mf.mo_coeff, mf.mo_energy
else:
    # 'core' and 'uniform' both need eps for the mu bracket below (and
    # 'core' for its guess proper); 'uniform' ignores C entirely.
    eps, C = np.linalg.eigh(h1e)

# ============ 2. Exact RI integrals B[P,p,q] (site basis, no AO->MO) ========
B, sign = ri_from_eri(eri_ao)
naux = B.shape[0]
n_attr = int((sign < 0).sum())
print(f"RI:  naux = {naux}" +
      (f"  ({n_attr} attractive/signed auxiliary mode(s))" if n_attr else ""))

MU_LO, MU_HI = eps.min() - 2.0, eps.max() + 2.0   # fixed bracket, as in
                                                   # scgw_hubbard.py

def veff(dm):
    """J[dm] - 1/2 K[dm] from the (possibly signed) RI factorization."""
    J = np.einsum('P,Ppq,P->pq', sign, B, np.einsum('Prs,rs->P', B, dm))
    K = np.einsum('P,Ppr,rs,Psq->pq', sign, B, dm, B, optimize=True)
    return J - 0.5*K

def pairing_delta(panom):
    """Delta[Panom] = SIGMA * sum_P sign_P B_Ppq (sum_rs B_Prs Panom_rs) --
    same RI contraction pattern as the Hartree term in veff(), fed the
    anomalous density instead of the normal one (matches QuAcK's
    anomalous_matrix_AO_basis.f90)."""
    return SIGMA * np.einsum('P,Ppq,P->pq', sign, B, np.einsum('Prs,rs->P', B, panom))


# ============================ 0. guess for P and Panom ======================
if _args.init == "uniform":
    # Skip any diagonalization for the guess itself: distribute nelec
    # homogeneously over every site, same P_ii/Panom_ii everywhere -- a
    # manifestly translationally-symmetric starting point (unlike hf/core,
    # which pick *some* eigenbasis that, at a degenerate filling, may
    # already be an arbitrary symmetry-broken choice -- see README). The
    # Panom seed is still nonzero (same BCS-style u*v formula as below,
    # just evaluated once for the single uniform occupation rather than
    # per orbital): a genuinely zero guess Panom would immediately hit the
    # same "Delta=0 gives a step-function Tr[R_11](mu)" problem documented
    # in DIIS_TRUST's docstring, for any nelec not already reachable by a
    # sharp integer per-site filling.
    occ_site = nelec / (2.0*n)   # per-site, per-spin target occupation
    P     = 2.0*occ_site*np.eye(n)
    Panom = np.sqrt(occ_site*(1.0 - occ_site))*np.eye(n)
    ref_label = "Uniform-guess"
    ref_E = np.einsum('pq,qp->', h1e, P) + core_energy
    print(f"{ref_label}: E = {ref_E:.8f} | nmo (sites) = {n} | "
          f"per-site occ (1 spin) = {occ_site:.4f}")
    print(f"Guess: uniform, P_ii = {2.0*occ_site:.4f}, "
          f"Panom_ii = {Panom[0,0]:.4f} on every site")
else:
    if _args.init == "core":
        gamma_core = 2.0 * C[:, :nocc] @ C[:, :nocc].T
        ref_label = "Core-guess"
        ref_E = np.einsum('pq,qp->', h1e, gamma_core) + core_energy
    else:
        ref_label, ref_E = "RHF", mf.e_tot
    print(f"{ref_label}: E = {ref_E:.8f} | nmo (sites) = {n} | "
          f"gap = {eps[nocc]-eps[nocc-1]:.4f}")

    # BCS ansatz on the guess orbitals (eps, C): every orbital gets a
    # genuinely fractional occupation and a sizeable pairing-amplitude
    # seed for an assumed constant gap Delta_guess = bandwidth -- see
    # module docstring.
    Delta_guess = eps.max() - eps.min()

    def _v2(mu_):
        xi = eps - mu_
        E = np.sqrt(xi**2 + Delta_guess**2)
        return 0.5*(1.0 - xi/E)

    mu_guess = brentq(lambda m: 2.0*_v2(m).sum() - nelec, MU_LO, MU_HI, xtol=1e-12)
    v2 = _v2(mu_guess)
    xi = eps - mu_guess
    uv = 0.5*Delta_guess/np.sqrt(xi**2 + Delta_guess**2)
    P     = 2.0 * (C * v2) @ C.T
    Panom = (C * uv) @ C.T
    print(f"Guess: BCS ansatz, Delta_guess = {Delta_guess:.4f} (bandwidth) | "
          f"mu_guess = {mu_guess:+.4f} | Occ range = [{v2.min():.4f},{v2.max():.4f}]")


# ========================= diis (shared pattern) =============================
# Commutator-based DIIS error, exactly as RHFB.f90 does it: err = [H, R] =
# H.R_old - R_old.H (their err_ao = matmul(H_HFB_ao,matmul(R_ao_old,S_ao))
# - matmul(matmul(S_ao,R_ao_old),H_HFB_ao), with S=I here). This is NOT the
# same as a naive raw-vs-current difference of (F,Delta) -- and the
# difference matters: [H,R]=0 for ANY choice of eigenvectors within a
# degenerate subspace of H (rotating degenerate eigenvectors among
# themselves never breaks H@R=R@H), so unlike a raw-vs-current residual,
# it is gauge-invariant to exactly the kind of harmless degenerate-
# subspace-mixing ambiguity that a fractional nelec can force mu onto
# (see git history for the diagnosis: a naive residual stayed pinned at
# ~0.15 regardless of mixing in that case, even though the energy itself
# converged cleanly -- that residual was measuring an inert gauge freedom,
# not real error).
DIIS_TRUST = 3.0   # reject a DIIS step that moves further than this
                   # multiple of the plain-mixing step (cheap extra safety)

def diis_step(hist_vecs, hist_errs, current, raw, error, mix=MIX, max_hist=DIIS_MAX_HIST):
    """Pulay/commutator DIIS: extrapolate the raw update using a history
    of (raw, externally-supplied commutator error) pairs."""
    plain = (1 - mix) * current + mix * raw
    hist_vecs.append(raw.copy())
    hist_errs.append(error.copy())
    if len(hist_vecs) > max_hist:
        hist_vecs.pop(0); hist_errs.pop(0)
    m = len(hist_vecs)
    if m < 2:
        return plain
    Bm = np.empty((m + 1, m + 1))
    for i in range(m):
        for j in range(m):
            Bm[i, j] = np.dot(hist_errs[i], hist_errs[j])
    Bm[:m, m] = -1.0; Bm[m, :m] = -1.0; Bm[m, m] = 0.0
    rhs = np.zeros(m + 1); rhs[m] = -1.0
    try:
        c = np.linalg.solve(Bm, rhs)[:m]
    except np.linalg.LinAlgError:
        return plain
    diis = sum(c[i] * hist_vecs[i] for i in range(m))
    if np.linalg.norm(diis - current) > DIIS_TRUST * max(np.linalg.norm(plain - current), 1e-300):
        return plain
    return diis


# ========================= 1-4. self-consistency loop =======================
def bogoliubov_matrix(F_, Delta_, mu_):
    H = np.zeros((2*n, 2*n))
    Fmu = F_ - mu_*np.eye(n)
    H[:n, :n] = Fmu
    H[n:, n:] = -Fmu
    H[:n, n:] = Delta_
    H[n:, :n] = Delta_
    return H

def trace_R11(mu_try, F_, Delta_):
    """Tr[R_11] for the given (F,Delta,mu): diagonalize H_HFB, fill the n
    lowest (= negative-energy, for a gapped spectrum) quasiparticle states."""
    w, W = np.linalg.eigh(bogoliubov_matrix(F_, Delta_, mu_try))
    Wlo = W[:, :n]
    return Wlo @ Wlo.T, w

def full_R(P_, Panom_):
    """The full 2n x 2n generalized density from (P, Panom): R_11=P/2,
    R_22=I-P/2, R_12=R_21=Panom (matches RHFB.f90's R_ao construction)."""
    Rf = np.zeros((2*n, 2*n))
    Rf[:n, :n] = 0.5*P_
    Rf[n:, n:] = np.eye(n) - 0.5*P_
    Rf[:n, n:] = Panom_
    Rf[n:, :n] = Panom_
    return Rf

F     = h1e + veff(P)
Delta = pairing_delta(Panom)
diis_hist_vecs, diis_hist_errs = [], []
E_old = ref_E
n_stable = 0
N_STABLE_REQUIRED = 5

for it in range(1, MAXITER+1):
    F_raw     = h1e + veff(P)
    Delta_raw = pairing_delta(Panom)

    # mu consistent with the RAW (pre-mix) update, and the commutator
    # error against the PREVIOUS (pre-update) density -- both exactly as
    # in RHFB.f90's DIIS step (see module/DIIS_TRUST docstrings above).
    mu_raw = brentq(lambda m: trace_R11(m, F_raw, Delta_raw)[0][:n, :n].trace() - 0.5*nelec,
                     MU_LO, MU_HI, xtol=1e-12)
    H_raw  = bogoliubov_matrix(F_raw, Delta_raw, mu_raw)
    R_prev = full_R(P, Panom)
    commutator = H_raw @ R_prev - R_prev @ H_raw
    dConv = np.max(np.abs(commutator))

    n1 = F.size
    current_vec = np.concatenate([F.ravel(), Delta.ravel()])
    raw_vec     = np.concatenate([F_raw.ravel(), Delta_raw.ravel()])
    if it <= DIIS_WARMUP:
        new_vec = (1-MIX)*current_vec + MIX*raw_vec
    else:
        new_vec = diis_step(diis_hist_vecs, diis_hist_errs, current_vec, raw_vec,
                             commutator.ravel())
    F     = new_vec[:n1].reshape(F.shape)
    Delta = new_vec[n1:].reshape(Delta.shape)

    # ---- chemical potential: Tr[R_11] = nelec/2, exactly -------------------
    mu = brentq(lambda m: trace_R11(m, F, Delta)[0][:n, :n].trace() - 0.5*nelec,
                MU_LO, MU_HI, xtol=1e-12)
    R, eHFB_state = trace_R11(mu, F, Delta)
    P     = 2.0 * R[:n, :n]
    Panom = R[:n, n:]

    E_static = np.einsum('pq,qp->', h1e, P) + 0.5*np.einsum('pq,qp->', P, veff(P))
    EL       = np.einsum('pq,qp->', Panom, Delta)
    E_tot    = E_static + EL + core_energy

    print(f"it {it:2d}  E = {E_tot:.10f}  EL(pairing) = {EL:.6f}  mu = {mu:+.4f}  "
          f"||Panom|| = {np.linalg.norm(Panom):.4e}  dConv = {dConv:.2e}")
    # Converged if energy is stable AND dConv is tiny (the normal case),
    # OR energy alone has been stable for several iterations running.
    # The fallback matters when Delta -> 0 exactly (no pairing): the
    # off-diagonal part of Panom then has literally no feedback into
    # anything (P, Delta, mu, energy all stop depending on it), so it is a
    # true zero mode that drifts under residual numerical noise forever --
    # dConv picks that up (via R_prev in the commutator) and never fully
    # vanishes even once the physically meaningful quantities have solidly
    # converged, which the energy-stability streak below correctly credits.
    e_stable = abs(E_tot - E_old) < E_TOL
    n_stable = n_stable + 1 if e_stable else 0
    if (e_stable and dConv < S_TOL) or n_stable >= N_STABLE_REQUIRED:
        print("Converged.")
        break
    E_old = E_tot

print(f"\nRHFB total energy : {E_tot:.10f}")
print(f"{ref_label} total energy  : {ref_E:.8f}")
print(f"Pairing energy    : {EL:.10f}")
print(f"Tr[P] (should be nelec={nelec}): {np.trace(P):.6f}")

n_occ = np.linalg.eigvalsh(0.5*P)[::-1]
print("Natural occupations, 1 spin channel (top 8):",
      np.array2string(n_occ[:8], precision=4))
print("\nQuasiparticle energies (2n, ascending):")
print(np.array2string(eHFB_state, precision=4))

np.set_printoptions(precision=6, suppress=True, linewidth=200)
print(f"\nConverged normal density matrix in the site basis, 1 spin channel "
      f"(Tr = {0.5*np.trace(P):.6f}):")
print(0.5*P)
print("Site occupations (diagonal):", np.diag(0.5*P))

print(f"\nConverged anomalous density matrix in the site basis "
      f"(||Panom|| = {np.linalg.norm(Panom):.6f}):")
print(Panom)
