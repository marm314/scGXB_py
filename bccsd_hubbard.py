#!/usr/bin/env python3
"""
Bogoliubov coupled cluster (BCCSD) for the 2D Hubbard model -- numpy only.

Formulation
-----------
Following Signoracci, Duguet, Hagen, Kvaal, PRC 91, 064320 (2015)
(``Ab initio Bogoliubov coupled cluster theory for open-shell nuclei'')
the grand-canonical Hamiltonian  Omega = H - mu N  is written in the
quasi-particle (QP) basis of an HFB vacuum |Phi>,

    Omega = Omega^[00] + Omega^[11] + Omega^[20] + Omega^[02]
          + Omega^[22] + Omega^[31] + Omega^[13] + Omega^[40] + Omega^[04],

and the wave function is  |Psi> = exp(T) |Phi>  with  T = T2 + T4,
    T2 = 1/2   sum  t_{k1 k2}          beta+_k1 beta+_k2           (2-QP)
    T4 = 1/24  sum  t_{k1 k2 k3 k4}    beta+_k1 ... beta+_k4       (4-QP).
The singles/doubles of the usual (ph) language are therefore

    t1  <->  2-QP amplitudes  (T2 of Duguet)
    t2  <->  4-QP amplitudes  (T4 of Duguet)

For a spin-singlet (S_z conserving) problem, the particle-hole transformation
of the spin-down species,  c_{i dn} = d^+_i , turns the S_z-conserving
Bogoliubov problem into an ordinary *number conserving* problem with
2*n_sites spin orbitals ("up" and "d") and n_sites particles.  The HFB vacuum
becomes an ordinary Slater determinant (n_sites occupied Nambu/QP orbitals)
and the 2-QP / 4-QP excitations of the vacuum are exactly its
particle-hole singles / doubles.  Therefore BCCSD == generalised CCSD
(spin-orbital, non-HF reference with f_ov != 0 once Delta_mu != 0) on this
transformed Hamiltonian.  This is the same route as the HFB-CCSD data in
Data_Scripts_JT/HFB_CCSD (libdmet trans_ph + GCCSD).

Particle number is restored on average: Delta_mu is adjusted so that
<N>_CC = N_target.  With fixed HFB orbitals,
    <N>_CC = N_Phi - d Ecorr / d mu ,
so <N> is obtained here from a central finite difference of the CC
correlation energy (no Lambda equations needed).

Hubbard Hamiltonian (same convention as the HFB_CCSD data):
    H = -t sum_<ij>,s c+_is c_js  +  U sum_i n_i,up n_i,dn
(no -U/2 shift; for a length-2 direction the single bond is counted once).

ph-transformed Hamiltonian (spin orbitals [0,n) = up, [n,2n) = d):
    h_uu = h_hop + U ,   h_dd = -h_hop^T ,   V_{u d u d} = -U  (on-site)
    N_phys = N_up + n - N_d .
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# --------------------------------------------------------------------------
# Hamiltonian
# --------------------------------------------------------------------------

def hubbard_hopping(Lx, Ly, t=1.0, pbc=True):
    """-t * adjacency matrix. A bond is *set* (not accumulated) so that a
    length-2 periodic direction has a single bond (matches the CSV data)."""
    n = Lx * Ly
    A = np.zeros((n, n))
    for x in range(Lx):
        for y in range(Ly):
            i = x * Ly + y
            for dx, dy in ((1, 0), (0, 1)):
                xx, yy = x + dx, y + dy
                if pbc:
                    xx %= Lx
                    yy %= Ly
                elif xx >= Lx or yy >= Ly:
                    continue
                j = xx * Ly + yy
                if j != i:
                    A[i, j] = A[j, i] = 1.0
    return -t * A


def ph_hamiltonian(h, U):
    """Particle-hole transformed Hubbard Hamiltonian.
    Returns h1 (2n x 2n), antisymmetrised A_pqrs = <pq||rs>, constant."""
    n = h.shape[0]
    N = 2 * n
    h1 = np.zeros((N, N))
    h1[:n, :n] = h + U * np.eye(n)
    h1[n:, n:] = -h.T
    V = np.zeros((N, N, N, N))
    for i in range(n):
        u, d = i, n + i
        V[u, d, u, d] = -U
        V[d, u, d, u] = -U
    A = V - V.transpose(0, 1, 3, 2)
    return h1, A, float(np.trace(h))


def zmat(n):
    """Z = diag(+1 (up), -1 (d)):  N_phys = n + <Z>."""
    return np.diag(np.r_[np.ones(n), -np.ones(n)])


# --------------------------------------------------------------------------
# HFB (= generalised HF of the ph-transformed Hamiltonian, nocc = n)
# --------------------------------------------------------------------------

def gamma(A, D):
    return np.einsum('prqs,sr->pq', A, D, optimize=True)


def hf_energy(h1, A, D, const=0.0):
    G = gamma(A, D)
    return const + np.sum((h1 + 0.5 * G) * D)


def _occupy(F, n, nocc):
    e, C = np.linalg.eigh(F)
    Co = C[:, :nocc]
    return e, C, Co @ Co.T


def _fit_mu(F, Z, n, nocc, target, mu0=0.0):
    """mu such that N(D[F - mu Z]) = target; bisection on a bracket."""
    def Nof(mu):
        _, _, D = _occupy(F - mu * Z, n, nocc)
        return n + np.sum(Z * D) - target

    lo, hi = mu0 - 0.5, mu0 + 0.5
    flo, fhi = Nof(lo), Nof(hi)
    k = 0
    while flo * fhi > 0 and k < 40:
        lo -= 1.0
        hi += 1.0
        flo, fhi = Nof(lo), Nof(hi)
        k += 1
    if flo * fhi > 0:
        return mu0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        fm = Nof(mid)
        if fm == 0.0 or (hi - lo) < 1e-13:
            return mid
        if flo * fm < 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


def bcs_guess(h, U, nelec, delta0=0.5):
    """Singlet s-wave BdG guess in the ph picture."""
    n = h.shape[0]
    h1, _, _ = ph_hamiltonian(h, U)
    F = h1.copy()
    F[:n, n:] += delta0 * np.eye(n)
    F[n:, :n] += delta0 * np.eye(n)
    Z = zmat(n)
    mu = _fit_mu(F, Z, n, n, nelec)
    _, _, D = _occupy(F - mu * Z, n, n)
    return D


def run_hfb(h, U, nelec, D0=None, delta0=0.5, max_cycle=1000, tol=1e-10,
            mix=0.5, diis_dim=8, verbose=0, fix_number=True):
    """Number-averaged HFB.  Returns dict with orbitals, mu_hfb, energies."""
    n = h.shape[0]
    h1, A, const = ph_hamiltonian(h, U)
    Z = zmat(n)
    D = bcs_guess(h, U, nelec, delta0) if D0 is None else D0.copy()
    mu = 0.0
    Fs, Es = [], []
    Eold = 0.0
    conv = False
    for it in range(max_cycle):
        F = h1 + gamma(A, D)
        err = F @ D - D @ F
        Fs.append(F.copy())
        Es.append(err.copy())
        if len(Fs) > diis_dim:
            Fs.pop(0)
            Es.pop(0)
        if len(Fs) >= 2:
            m = len(Fs)
            B = -np.ones((m + 1, m + 1))
            B[m, m] = 0.0
            for a in range(m):
                for b in range(m):
                    B[a, b] = np.sum(Es[a] * Es[b])
            rhs = np.zeros(m + 1)
            rhs[m] = -1.0
            try:
                c = np.linalg.solve(B, rhs)[:m]
                Fx = sum(ci * Fi for ci, Fi in zip(c, Fs))
            except np.linalg.LinAlgError:
                Fx = F
        else:
            Fx = F
        if fix_number:
            mu = _fit_mu(Fx, Z, n, n, nelec, mu)
        _, C, Dn = _occupy(Fx - mu * Z, n, n)
        if len(Fs) < 2:
            D = (1 - mix) * D + mix * Dn
        else:
            D = Dn
        E = hf_energy(h1, A, D, const)
        gnorm = np.linalg.norm(err)
        if gnorm < tol and abs(E - Eold) < tol:
            conv = True
            break
        Eold = E
    # final orbitals from the converged Fock operator
    F = h1 + gamma(A, D)
    if fix_number:
        mu = _fit_mu(F, Z, n, n, nelec, mu)
    eps, C, D = _occupy(F - mu * Z, n, n)
    E = hf_energy(h1, A, D, const)
    Nphi = n + np.sum(Z * D)
    return dict(converged=conv, iterations=it + 1, E=E, D=D, C=C, eps=eps,
                mu=mu, N=Nphi, kappa=np.linalg.norm(D[:n, n:]),
                h1=h1, A=A, const=const, nocc=n, Z=Z,
                comm=np.linalg.norm(F @ D - D @ F))


def site_guess(n, pair_sites, noise=0.0, seed=0):
    """Density guess occupying SITE-basis orbitals in the ph picture.
    A doubly occupied site i is (up_i occupied, d_i empty); an empty site is
    (up_i empty, d_i occupied).  len(pair_sites) pairs -> N = 2*len(pairs)."""
    occ = np.zeros(2 * n)
    for i in range(n):
        if i in pair_sites:
            occ[i] = 1.0
        else:
            occ[n + i] = 1.0
    D = np.diag(occ)
    if noise > 0:
        rng = np.random.default_rng(seed)
        P = rng.normal(size=D.shape) * noise
        P = 0.5 * (P + P.T)
        _, _, D = _occupy(-D + P, n, n)   # lowest eig of -D = occupied
    return D


def read_quack_hfb_bin(path):
    """Read QuAcK's `hfb_bin` (write_restart_HFB): Fortran unformatted
    sequential, one record per value.  Returns nBas, chem_pot, c, Occ."""
    import struct
    recs = []
    with open(path, 'rb') as fh:
        buf = fh.read()
    pos = 0
    while pos < len(buf):
        (ln,) = struct.unpack_from('<i', buf, pos)
        recs.append(buf[pos + 4:pos + 4 + ln])
        pos += 8 + ln
    nBas = struct.unpack('<i', recs[0])[0]
    nOrb = struct.unpack('<i', recs[1])[0]
    mu = struct.unpack('<d', recs[2])[0]
    vals = np.array([struct.unpack('<d', r)[0] for r in recs[3:3 + nBas * nOrb + nOrb]])
    c = vals[:nBas * nOrb].reshape(nOrb, nBas).T      # c(ibas, iorb)
    occ = vals[nBas * nOrb:]
    return nBas, mu, c, occ


def density_from_quack(c, occ):
    """ph-picture density from QuAcK RHFB natural orbitals / occupations.
    rho = sum Occ c c^T ; kappa = sum sqrt(Occ(1-Occ)) c c^T (QuAcK restart
    convention); D = [[rho, kappa], [kappa, 1-rho]]  (d = c_dn^+)."""
    rho = (c * occ) @ c.T
    kap = (c * np.sqrt(np.abs(occ * (1 - occ)))) @ c.T
    n = c.shape[0]
    D = np.zeros((2 * n, 2 * n))
    D[:n, :n] = rho
    D[n:, n:] = np.eye(n) - rho
    D[:n, n:] = kap
    D[n:, :n] = kap
    return D


def hfb_from_density(h, U, D0, mu):
    """HFB reference from an externally converged density (e.g. QuAcK RHFB)
    and its chemical potential.  No SCF: orbitals = eigenvectors of
    F[D0] - mu Z, occupied = lowest n."""
    n = h.shape[0]
    h1, A, const = ph_hamiltonian(h, U)
    Z = zmat(n)
    F = h1 + gamma(A, D0)
    eps, C, D = _occupy(F - mu * Z, n, n)
    E = hf_energy(h1, A, D, const)
    return dict(converged=True, iterations=0, E=E, D=D, C=C, eps=eps, mu=mu,
                N=n + np.sum(Z * D), kappa=np.linalg.norm(D[:n, n:]),
                h1=h1, A=A, const=const, nocc=n, Z=Z,
                comm=np.linalg.norm((F - mu * Z) @ D - D @ (F - mu * Z)), start='quack')


def hfb_from_quack(h, U, hfb_bin_path):
    _, mu, c, occ = read_quack_hfb_bin(hfb_bin_path)
    return hfb_from_density(h, U, density_from_quack(c, occ), mu)


def run_hfb_multistart(h, U, nelec, n_random=6, verbose=0, **kw):
    """Several starts (BCS + site-basis patterns); lowest converged energy."""
    n = h.shape[0]
    npair = nelec // 2
    starts = [('bcs', bcs_guess(h, U, nelec, 0.5))]
    sites = list(range(n))
    starts.append(('site-even', site_guess(n, set(sites[::max(n // npair, 1)][:npair]), 0.05)))
    starts.append(('site-first', site_guess(n, set(sites[:npair]), 0.05)))
    rng = np.random.default_rng(7)
    for k in range(n_random):
        ps = set(rng.choice(n, npair, replace=False).tolist())
        starts.append((f'site-rand{k}', site_guess(n, ps, 0.05, seed=k)))
    best = None
    for name, D0 in starts:
        r = run_hfb(h, U, nelec, D0=D0, **kw)
        r['start'] = name
        if verbose:
            print(f"   HFB start {name:12s} E={r['E']:.8f} kappa={r['kappa']:.4f} conv={r['converged']}")
        if r['converged'] and (best is None or r['E'] < best['E'] - 1e-9):
            best = r
    return best


# --------------------------------------------------------------------------
# Spin-orbital CCSD (Stanton-Gauss-Watts-Bartlett), general reference
# --------------------------------------------------------------------------

def _pab(X):  # P(ab) on the last two axes
    return X - X.transpose(0, 1, 3, 2)


def _pij(X):  # P(ij) on the first two axes
    return X - X.transpose(1, 0, 2, 3)


def _es(*a):
    return np.einsum(*a, optimize=True)


def cc_residual_update(t1, t2, f, A, no):
    """One Jacobi update (returns new t1, t2)."""
    o, v = slice(0, no), slice(no, None)
    fov, foo, fvv = f[o, v], f[o, o], f[v, v]
    oovv = A[o, o, v, v]
    ooov = A[o, o, o, v]
    oovo = A[o, o, v, o]
    vovv = A[v, o, v, v]
    ovvv = A[o, v, v, v]
    ovvo = A[o, v, v, o]
    ovov = A[o, v, o, v]
    ovoo = A[o, v, o, o]
    vvvo = A[v, v, v, o]

    tt = _es('ia,jb->ijab', t1, t1)
    ttas = tt - tt.transpose(0, 1, 3, 2)
    tau_t = t2 + 0.5 * ttas
    tau = t2 + ttas

    Fae = fvv - np.diag(np.diag(fvv))
    Fae = Fae - 0.5 * _es('me,ma->ae', fov, t1) \
        + _es('mf,amef->ae', t1, vovv) \
        - 0.5 * _es('mnaf,mnef->ae', tau_t, oovv)
    Fmi = foo - np.diag(np.diag(foo))
    Fmi = Fmi + 0.5 * _es('ie,me->mi', t1, fov) \
        + _es('ne,mnie->mi', t1, ooov) \
        + 0.5 * _es('inef,mnef->mi', tau_t, oovv)
    Fme = fov + _es('nf,mnef->me', t1, oovv)

    Wmnij = A[o, o, o, o] + _es('je,mnie->mnij', t1, ooov) \
        - _es('ie,mnje->mnij', t1, ooov) \
        + 0.25 * _es('ijef,mnef->mnij', tau, oovv)
    Wabef = A[v, v, v, v] - _es('mb,amef->abef', t1, vovv) \
        + _es('ma,bmef->abef', t1, vovv) \
        + 0.25 * _es('mnab,mnef->abef', tau, oovv)
    Wmbej = ovvo + _es('jf,mbef->mbej', t1, ovvv) \
        - _es('nb,mnej->mbej', t1, oovo) \
        - _es('jnfb,mnef->mbej', 0.5 * t2 + _es('jf,nb->jnfb', t1, t1), oovv)

    # T1
    r1 = fov.copy()
    r1 += _es('ie,ae->ia', t1, Fae)
    r1 -= _es('ma,mi->ia', t1, Fmi)
    r1 += _es('imae,me->ia', t2, Fme)
    r1 -= _es('nf,naif->ia', t1, ovov)
    r1 -= 0.5 * _es('imef,maef->ia', t2, ovvv)
    r1 -= 0.5 * _es('mnae,nmei->ia', t2, oovo)

    # T2
    r2 = oovv.copy()
    tmp = Fae - 0.5 * _es('mb,me->be', t1, Fme)       # [b,e] -> be
    X1 = _es('ijae,be->ijab', t2, tmp)
    r2 += _pab(X1)
    tmp = Fmi + 0.5 * _es('je,me->mj', t1, Fme)
    X2 = _es('imab,mj->ijab', t2, tmp)
    r2 -= _pij(X2)
    r2 += 0.5 * _es('mnab,mnij->ijab', tau, Wmnij)
    r2 += 0.5 * _es('ijef,abef->ijab', tau, Wabef)
    Y = _es('imae,mbej->ijab', t2, Wmbej) \
        - _es('ie,ma,mbej->ijab', t1, t1, ovvo)
    r2 += Y - Y.transpose(1, 0, 2, 3) - Y.transpose(0, 1, 3, 2) \
        + Y.transpose(1, 0, 3, 2)
    r2 += _pij(_es('ie,abej->ijab', t1, vvvo))
    r2 -= _pab(_es('ma,mbij->ijab', t1, ovoo))

    eo = np.diag(foo)
    ev = np.diag(fvv)
    D1 = eo[:, None] - ev[None, :]
    D2 = eo[:, None, None, None] + eo[None, :, None, None] \
        - ev[None, None, :, None] - ev[None, None, None, :]
    return r1 / D1, r2 / D2


def cc_energy(t1, t2, f, A, no):
    o, v = slice(0, no), slice(no, None)
    return np.sum(f[o, v] * t1) + 0.25 * np.sum(A[o, o, v, v] * t2) \
        + 0.5 * _es('ia,jb,ijab->', t1, t1, A[o, o, v, v])


def ccsd(f, A, no, t1=None, t2=None, tol=1e-10, max_cycle=300,
         diis_dim=8, verbose=0):
    nv = f.shape[0] - no
    if t1 is None:
        t1 = np.zeros((no, nv))
        t2 = np.zeros((no, no, nv, nv))
        # MP2-like start
        _, t2 = cc_residual_update(t1, t2, f, A, no)
    t1 = t1.copy()
    t2 = t2.copy()
    hist = []
    e_old = cc_energy(t1, t2, f, A, no)
    conv = False
    for it in range(max_cycle):
        n1, n2 = cc_residual_update(t1, t2, f, A, no)
        vec = np.r_[n1.ravel(), n2.ravel()]
        old = np.r_[t1.ravel(), t2.ravel()]
        err = vec - old
        hist.append((vec.copy(), err.copy()))
        if len(hist) > diis_dim:
            hist.pop(0)
        if len(hist) >= 2:
            m = len(hist)
            B = -np.ones((m + 1, m + 1))
            B[m, m] = 0.0
            for a in range(m):
                for b in range(m):
                    B[a, b] = hist[a][1] @ hist[b][1]
            rhs = np.zeros(m + 1)
            rhs[m] = -1.0
            try:
                c = np.linalg.solve(B, rhs)[:m]
                vec = sum(ci * h[0] for ci, h in zip(c, hist))
            except np.linalg.LinAlgError:
                pass
        t1 = vec[:t1.size].reshape(t1.shape)
        t2 = vec[t1.size:].reshape(t2.shape)
        e = cc_energy(t1, t2, f, A, no)
        if verbose:
            print(f"   CC it {it:3d}  Ecorr {e:.12f}  |dt| {np.linalg.norm(err):.2e}")
        if np.linalg.norm(err) < tol and abs(e - e_old) < tol * 0.1:
            conv = True
            break
        e_old = e
    return dict(e_corr=e, t1=t1, t2=t2, converged=conv, iterations=it + 1)


# --------------------------------------------------------------------------
# BCCSD driver: CC in the HFB QP basis with <N> fixed through Delta_mu
# --------------------------------------------------------------------------

class BCCSD:
    """CC in the HFB QP (Nambu) basis with <N> fixed through Delta_mu.

    convention='number' : Omega = H - (mu_HFB + Dmu) N      (grand-canonical,
                          Signoracci et al.; Dmu couples to the number op.)
    convention='jt'     : f = f(mu_HFB) - Dmu*diag(+1 occ, -1 vir) in the QP
                          basis, i.e. a rigid shift of the QP spectrum, as in
                          Data_Scripts_JT/HFB_CCSD (fock_1[:nao]-=mu,
                          fock_1[nao:]+=mu on the MO-basis Fock).  Reproduces
                          the CSV data (2x8, U=-5: Dmu=-0.055086, -20.9194650)
                          but is NOT -Dmu*N.
    In both cases <N>_CC is the physical number operator expectation value,
    <N> = N_Phi - dEcorr/d(eps) for a perturbation -eps*N (fixed orbitals).
    """

    def __init__(self, hfb, convention='number'):
        self.hfb = hfb
        C = hfb['C']
        self.no = hfb['nocc']
        n = self.no
        self.convention = convention
        self.Z = hfb['Z']
        self.h1_mo = C.T @ hfb['h1'] @ C
        self.Zmo = C.T @ self.Z @ C
        self.shift = np.diag(np.r_[np.ones(n), -np.ones(n)])
        self.A_mo = np.einsum('pqrs,pa,qb,rc,sd->abcd', hfb['A'], C, C, C, C,
                              optimize=True)
        self.Nphi = hfb['N']
        self._amp = (None, None)

    def fock(self, mu_tot, extra=None):
        no = self.no
        h = self.h1_mo - mu_tot * self.Zmo
        if extra is not None:
            h = h + extra
        return h + np.einsum('piqi->pq', self.A_mo[:, :no, :, :no])

    def base_fock(self, dmu):
        mu = self.hfb['mu']
        if self.convention == 'number':
            return self.fock(mu + dmu)
        if self.convention == 'jt':
            return self.fock(mu) - dmu * self.shift
        raise ValueError(self.convention)

    def solve(self, dmu, tol=1e-11, verbose=0, f=None):
        f = self.base_fock(dmu) if f is None else f
        res = ccsd(f, self.A_mo, self.no, *self._amp, tol=tol, verbose=verbose,
                   max_cycle=120)
        self._amp = (res['t1'], res['t2'])
        return res

    def number(self, dmu, h=2e-4, tol=1e-11):
        """<N>_CC = N_Phi - dEcorr/d eps  (perturbation -eps*N, central FD)."""
        fb = self.base_fock(dmu)
        ep = self.solve(dmu, tol, f=fb - h * self.Zmo)['e_corr']
        em = self.solve(dmu, tol, f=fb + h * self.Zmo)['e_corr']
        return self.Nphi - (ep - em) / (2 * h)

    def lambda_state(self, dmu, tol=1e-9):
        """Solve T and Lambda at Delta_mu; returns (cc result, lambda dict)."""
        import bccsd_lambda as bl
        f = self.base_fock(dmu)
        res = self.solve(dmu, f=f)
        lam = bl.solve_lambda(res['t1'], res['t2'], f, self.A_mo, self.no, tol=tol)
        return res, lam

    def number_lambda(self, dmu, tol=1e-9):
        """<N>_CC = N_Phi + <G,Z>   (exact Lambda response, no finite diff)."""
        import bccsd_lambda as bl
        res, lam = self.lambda_state(dmu, tol)
        return self.Nphi + bl.one_body_response(lam, self.Zmo, self.no), res, lam

    def density(self, lam):
        """Total (reference + Lambda correlation, symmetrised) 1-RDM in the
        site/Nambu basis of the ph picture, and its kappa block norm."""
        import bccsd_lambda as bl
        no = self.no
        rho = bl.correlation_density(lam, no, 2 * no)
        rho[:no, :no] += np.eye(no)
        C = self.hfb['C']
        D = C @ rho @ C.T
        n = no
        return D, np.linalg.norm(D[:n, n:]), n + np.sum(self.Z * D)

    def rdms(self, dmu, tol=1e-9):
        """1- and 2-RDM (Lambda) at Delta_mu, in the QP/MO basis and in the
        site (ph-picture) basis, plus diagnostics.
        Gamma_pqrs = <p+ q+ s r>, rho_pq = <p+ q>, H = h p+q + 1/4 A p+q+sr."""
        import bccsd_lambda as bl
        no = self.no
        nso = 2 * no
        res, lam = self.lambda_state(dmu, tol)
        f = self.base_fock(dmu)
        rc, gc, L = bl.rdm2_mo(res['t1'], res['t2'], lam, f, self.A_mo, no)
        r0, g0 = bl.rdm_ref(no, nso)
        rho_mo, gam_mo = r0 + rc, g0 + gc
        C = self.hfb['C']
        rho = C @ rho_mo @ C.T
        gam = np.einsum('abcd,pa,qb,rc,sd->pqrs', gam_mo, C, C, C, C, optimize=True)
        A, h1, Z = self.hfb['A'], self.hfb['h1'], self.Z
        n = no
        Nop = n + np.sum(Z * rho)
        # <N^2> - <N>^2 with N = n + sum_p Z_pp n_p
        zz = np.diag(Z)
        nn = np.einsum('pqpq,p,q->', gam, zz, zz) + np.sum(zz * zz * np.diag(rho))
        varN = nn - np.sum(zz * np.diag(rho)) ** 2
        out = dict(rho_mo=rho_mo, gamma_mo=gam_mo, rho=rho, gamma=gam,
                   N=Nop, varN=varN,
                   E_H=np.sum(h1 * rho) + 0.25 * np.sum(A * gam) + self.hfb['const'],
                   kappa=np.linalg.norm(rho[:n, n:]),
                   trace2=np.einsum('pqpq->', gam), e_corr=res['e_corr'], L=L)
        return out

    def fit_dmu(self, target, tol=1e-7, maxit=30, h=2e-4, max_step=0.02,
                use_lambda=True):
        """Secant on Delta_mu so that <N>_CC = target (step clamped: far from
        the root the CC equations stop converging and each failure is slow)."""
        Nf = (lambda x: self.number_lambda(x)[0]) if use_lambda \
            else (lambda x: self.number(x, h))
        x0 = 0.0
        g0 = Nf(x0) - target
        if abs(g0) < tol:
            return x0, g0
        x1 = x0 - 0.01 * np.sign(g0)
        g1 = Nf(x1) - target
        for _ in range(maxit):
            if abs(g1) < tol or g1 == g0:
                break
            step = -g1 * (x1 - x0) / (g1 - g0)
            step = float(np.clip(step, -max_step, max_step))
            x0, g0 = x1, g1
            x1 = x1 + step
            g1 = Nf(x1) - target
        return x1, g1


def run(Lx, Ly, nelec, U, t=1.0, delta0=0.5, fix_number=True, verbose=1,
        quack_hfb_bin=None, convention='number'):
    h = hubbard_hopping(Lx, Ly, t)
    if quack_hfb_bin is not None:
        hfb = hfb_from_quack(h, U, quack_hfb_bin)
    else:
        hfb = run_hfb_multistart(h, U, nelec, verbose=verbose)
    out = dict(U=U, hfb=hfb)
    bc = BCCSD(hfb, convention)
    if fix_number:
        dmu, gerr = bc.fit_dmu(nelec)
    else:
        dmu, gerr = 0.0, 0.0
    res = bc.solve(dmu)
    _, lam = bc.lambda_state(dmu)
    Dcc, kap_cc, N_cc = bc.density(lam)
    out.update(kappa_cc=kap_cc, N_cc=N_cc)
    out['bc'] = bc
    out.update(dmu=dmu, nerr=gerr, E_hfb=hfb['E'], e_corr=res['e_corr'],
               E_bccsd=hfb['E'] + res['e_corr'], cc_converged=res['converged'],
               t1=res['t1'], t2=res['t2'])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('--Lx', type=int, default=2)
    p.add_argument('--Ly', type=int, default=8)
    p.add_argument('--nelec', type=int, default=6)
    p.add_argument('--U', type=float, nargs='+', default=[-3.0])
    p.add_argument('--delta0', type=float, default=0.5)
    p.add_argument('--no-fix-number', action='store_true')
    p.add_argument('--quack-hfb-bin', default=None, help='QuAcK hfb_bin restart file (single U)')
    p.add_argument('--convention', choices=['number', 'jt'], default='number')
    p.add_argument('--save-rdms', default=None, help='write 1-/2-RDMs (site basis) to this .npz (single U)')
    a = p.parse_args()
    print(f"{'U':>6} {'E_HFB':>16} {'|k_HFB|':>9} {'E_BCCSD':>16} "
          f"{'Dmu':>10} {'<N>err':>8} {'|k_CC|':>8} conv")
    for U in a.U:
        r = run(a.Lx, a.Ly, a.nelec, U, delta0=a.delta0,
                fix_number=not a.no_fix_number,
                quack_hfb_bin=a.quack_hfb_bin, convention=a.convention)
        if a.save_rdms:
            R = r['bc'].rdms(r['dmu'])
            np.savez(a.save_rdms, rho=R['rho'], gamma=R['gamma'], rho_mo=R['rho_mo'],
                     C=r['hfb']['C'], U=U, dmu=r['dmu'], E_H=R['E_H'])
            print(f"   RDMs: N={R['N']:.8f} var(N)={R['varN']:.5f} |kappa|={R['kappa']:.5f} "
                  f"<H>(RDMs)={R['E_H']:.8f}  trGamma={R['trace2']:.5f} -> {a.save_rdms}")
        print(f"{U:6.2f} {r['E_hfb']:16.10f} {r['hfb']['kappa']:9.5f} "
              f"{r['E_bccsd']:16.10f} {r['dmu']:10.6f} {r['nerr']:8.1e} "
              f"{r['kappa_cc']:8.5f} {r['hfb']['converged']}/{r['cc_converged']}")


if __name__ == '__main__':
    main()
