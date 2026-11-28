#!/usr/bin/env python3
"""
Lambda (left-hand) amplitudes and the CC one-body density for the spin-orbital
CCSD of bccsd_hubbard.py  --  numpy only.

Lagrangian (R = residual of the T equations, t = (t1, t2)):

    L(t, lam; f) = E(t) + sum_ia lam1_ia R1_ia + 1/4 sum_ijab lam2_ijab R2_ijab ,
    R = N(t) - D t                      (N: update numerator, D: orbital-energy
                                         denominators, as in cc_residual_update)

dL/dt = 0 gives the Lambda equations.  Instead of hand-deriving them, the
residual is written once with a tiny reverse-mode autodiff over einsum
(`Node`), so that

    * dL/dt  -> Lambda equations (Jacobi + DIIS, same as the T equations)
    * dL/df  -> relaxed-orbital-free (Lambda) one-body density, i.e. the
                response of Ecorr to ANY one-body perturbation  f -> f + dX
                at fixed orbitals:   dEcorr = sum_pq G_pq dX_pq.
In particular <N>_CC = N_Phi + <G, Z>  for a perturbation -eps*N.

The t1/t2 here are the 2-QP / 4-QP amplitudes of Bogoliubov CC (see
bccsd_hubbard.py); lam1/lam2 are their Lambda partners.
"""
import numpy as np

# --------------------------------------------------------------------------
# minimal reverse-mode autodiff over einsum
# --------------------------------------------------------------------------


class Node:
    __array_ufunc__ = None            # numpy defers to Node's reflected ops
    _count = 0

    def __init__(self, v, parents=(), backs=()):
        self.v = v
        self.parents = list(parents)
        self.backs = list(backs)
        self.g = None
        Node._count += 1
        self.id = Node._count

    def __add__(s, o): return add(s, o)
    def __radd__(s, o): return add(o, s)
    def __sub__(s, o): return sub(s, o)
    def __rsub__(s, o): return sub(o, s)
    def __neg__(s): return smul(s, -1.0)
    def __mul__(s, c): return smul(s, c)
    def __rmul__(s, c): return smul(s, c)


def _v(x):
    return x.v if isinstance(x, Node) else x


def _mk(val, parents, backs):
    ps = [(p, b) for p, b in zip(parents, backs) if isinstance(p, Node)]
    if not ps:
        return val
    return Node(val, [p for p, _ in ps], [b for _, b in ps])


def add(a, b):
    return _mk(_v(a) + _v(b), (a, b), (lambda g: g, lambda g: g))


def sub(a, b):
    return _mk(_v(a) - _v(b), (a, b), (lambda g: g, lambda g: -g))


def smul(a, c):
    return _mk(_v(a) * c, (a,), (lambda g: g * c,))


def tr(x, axes):
    inv = np.argsort(axes)
    return _mk(np.transpose(_v(x), axes), (x,), (lambda g: np.transpose(g, inv),))


def offdiag(x):
    return _mk(_v(x) - np.diag(np.diag(_v(x))), (x,),
               (lambda g: g - np.diag(np.diag(g)),))


def dvec(x):
    return _mk(np.diag(_v(x)).copy(), (x,), (lambda g: np.diag(g),))


def es(subs, *ops):
    ins, out = subs.split('->')
    ins = ins.split(',')

    def mkb(k):
        others = [j for j in range(len(ins)) if j != k]
        sub_ = out + ',' + ','.join(ins[j] for j in others) + '->' + ins[k]

        def b(g):
            return np.einsum(sub_, g, *[_v(ops[j]) for j in others], optimize=True)
        return b
    val = np.einsum(subs, *[_v(o) for o in ops], optimize=True)
    return _mk(val, ops, [mkb(k) for k in range(len(ops))])


def backward(root):
    root.g = np.ones_like(root.v)
    seen, order = set(), []

    def visit(n):
        if id(n) in seen:
            return
        seen.add(id(n))
        for p in n.parents:
            visit(p)
        order.append(n)
    visit(root)
    for n in sorted(order, key=lambda n: -n.id):
        if n.g is None:
            continue
        for p, b in zip(n.parents, n.backs):
            c = b(n.g)
            p.g = c if p.g is None else p.g + c


# --------------------------------------------------------------------------
# CCSD residual numerator written with the ops above (works on arrays too)
# --------------------------------------------------------------------------

def blocks(A, no):
    o, v = slice(0, no), slice(no, None)
    return dict(oooo=A[o, o, o, o], ooov=A[o, o, o, v], oovo=A[o, o, v, o],
                oovv=A[o, o, v, v], vovv=A[v, o, v, v], ovvv=A[o, v, v, v],
                ovvo=A[o, v, v, o], ovov=A[o, v, o, v], ovoo=A[o, v, o, o],
                vvvo=A[v, v, v, o], vvvv=A[v, v, v, v])


def antisym2(t2):
    return 0.25 * (t2 - tr(t2, (1, 0, 2, 3)) - tr(t2, (0, 1, 3, 2))
                   + tr(t2, (1, 0, 3, 2)))


def cc_numerators(t1, t2, fov, foo, fvv, B):
    """(N1, N2) with the same algebra as bccsd_hubbard.cc_residual_update
    (diagonal Fock excluded from F_ae / F_mi; it lives in D)."""
    oovv, ooov, oovo = B['oovv'], B['ooov'], B['oovo']
    vovv, ovvv, ovvo = B['vovv'], B['ovvv'], B['ovvo']
    ovov, ovoo, vvvo = B['ovov'], B['ovoo'], B['vvvo']

    tt = es('ia,jb->ijab', t1, t1)
    ttas = tt - tr(tt, (0, 1, 3, 2))
    tau_t = t2 + 0.5 * ttas
    tau = t2 + ttas

    Fae = offdiag(fvv) - 0.5 * es('me,ma->ae', fov, t1) \
        + es('mf,amef->ae', t1, vovv) - 0.5 * es('mnaf,mnef->ae', tau_t, oovv)
    Fmi = offdiag(foo) + 0.5 * es('ie,me->mi', t1, fov) \
        + es('ne,mnie->mi', t1, ooov) + 0.5 * es('inef,mnef->mi', tau_t, oovv)
    Fme = fov + es('nf,mnef->me', t1, oovv)

    X = es('je,mnie->mnij', t1, ooov)
    Wmnij = B['oooo'] + X - tr(X, (0, 1, 3, 2)) \
        + 0.25 * es('ijef,mnef->mnij', tau, oovv)
    X = es('mb,amef->abef', t1, vovv)
    Wabef = B['vvvv'] - X + tr(X, (1, 0, 2, 3)) \
        + 0.25 * es('mnab,mnef->abef', tau, oovv)
    Wmbej = ovvo + es('jf,mbef->mbej', t1, ovvv) \
        - es('nb,mnej->mbej', t1, oovo) \
        - es('jnfb,mnef->mbej', 0.5 * t2 + es('jf,nb->jnfb', t1, t1), oovv)

    n1 = fov + es('ie,ae->ia', t1, Fae) - es('ma,mi->ia', t1, Fmi) \
        + es('imae,me->ia', t2, Fme) - es('nf,naif->ia', t1, ovov) \
        - 0.5 * es('imef,maef->ia', t2, ovvv) \
        - 0.5 * es('mnae,nmei->ia', t2, oovo)

    tmp = Fae - 0.5 * es('mb,me->be', t1, Fme)
    X1 = es('ijae,be->ijab', t2, tmp)
    tmp = Fmi + 0.5 * es('je,me->mj', t1, Fme)
    X2 = es('imab,mj->ijab', t2, tmp)
    Y = es('imae,mbej->ijab', t2, Wmbej) - es('ie,ma,mbej->ijab', t1, t1, ovvo)
    Z1 = es('ie,abej->ijab', t1, vvvo)
    Z2 = es('ma,mbij->ijab', t1, ovoo)
    n2 = oovv + (X1 - tr(X1, (0, 1, 3, 2))) - (X2 - tr(X2, (1, 0, 2, 3))) \
        + 0.5 * es('mnab,mnij->ijab', tau, Wmnij) \
        + 0.5 * es('ijef,abef->ijab', tau, Wabef) \
        + Y - tr(Y, (1, 0, 2, 3)) - tr(Y, (0, 1, 3, 2)) + tr(Y, (1, 0, 3, 2)) \
        + Z1 - tr(Z1, (1, 0, 2, 3)) - (Z2 - tr(Z2, (0, 1, 3, 2)))
    return n1, n2


def lagrangian(t1, t2, l1, l2, fov, foo, fvv, B):
    """L = E + l1.R1 + 1/4 l2.R2, R = N - D t.  Any of t1,t2,fov,foo,fvv may
    be Nodes; l1,l2 are constants."""
    t2 = antisym2(t2)
    n1, n2 = cc_numerators(t1, t2, fov, foo, fvv, B)
    eo, ev = dvec(foo), dvec(fvv)
    Dt1 = es('i,ia->ia', eo, t1) - es('a,ia->ia', ev, t1)
    Dt2 = es('i,ijab->ijab', eo, t2) + es('j,ijab->ijab', eo, t2) \
        - es('a,ijab->ijab', ev, t2) - es('b,ijab->ijab', ev, t2)
    R1 = n1 - Dt1
    R2 = n2 - Dt2
    E = es('ia,ia->', fov, t1) + 0.25 * es('ijab,ijab->', B['oovv'], t2) \
        + 0.5 * es('ia,jb,ijab->', t1, t1, B['oovv'])
    return E + es('ia,ia->', l1, R1) + 0.25 * es('ijab,ijab->', l2, R2)


# --------------------------------------------------------------------------
# Lambda solver + density
# --------------------------------------------------------------------------

def _grads(t1, t2, l1, l2, f, B, no):
    o, v = slice(0, no), slice(no, None)
    leaves = dict(t1=Node(t1), t2=Node(t2), fov=Node(f[o, v].copy()),
                  foo=Node(f[o, o].copy()), fvv=Node(f[v, v].copy()))
    L = lagrangian(leaves['t1'], leaves['t2'], l1, l2, leaves['fov'],
                   leaves['foo'], leaves['fvv'], B)
    backward(L)
    z = lambda x, like: np.zeros_like(like) if x.g is None else x.g
    return {k: z(n, n.v) for k, n in leaves.items()}, float(_v(L))


def solve_lambda(t1, t2, f, A, no, tol=1e-9, max_cycle=200, diis_dim=8,
                 verbose=0):
    """Solve dL/dt = 0 for (l1, l2) by Jacobi + DIIS.  Returns dict with
    l1, l2 and the f-gradients G (blocks ov, oo, vv)."""
    B = blocks(A, no)
    eo, ev = np.diag(f)[:no], np.diag(f)[no:]
    D1 = eo[:, None] - ev[None, :]
    D2 = eo[:, None, None, None] + eo[None, :, None, None] \
        - ev[None, None, :, None] - ev[None, None, None, :]
    l1 = t1.copy()
    l2 = t2.copy()
    hist = []
    conv = False
    for it in range(max_cycle):
        g, _ = _grads(t1, t2, l1, l2, f, B, no)
        r1 = g['t1'] / D1
        r2 = 4.0 * g['t2'] / D2
        n1, n2 = l1 + r1, l2 + r2
        vec = np.r_[n1.ravel(), n2.ravel()]
        err = np.r_[r1.ravel(), r2.ravel()]
        hist.append((vec, err))
        if len(hist) > diis_dim:
            hist.pop(0)
        if len(hist) >= 2:
            m = len(hist)
            M = -np.ones((m + 1, m + 1))
            M[m, m] = 0.0
            for a in range(m):
                for b in range(m):
                    M[a, b] = hist[a][1] @ hist[b][1]
            rhs = np.zeros(m + 1)
            rhs[m] = -1.0
            try:
                c = np.linalg.solve(M, rhs)[:m]
                vec = sum(ci * h[0] for ci, h in zip(c, hist))
            except np.linalg.LinAlgError:
                pass
        l1 = vec[:l1.size].reshape(l1.shape)
        l2 = vec[l1.size:].reshape(l2.shape)
        nrm = np.linalg.norm(err)
        if verbose:
            print(f"   Lambda it {it:3d} |dL/dt/D| {nrm:.2e}")
        if nrm < tol:
            conv = True
            break
    g, Lval = _grads(t1, t2, l1, l2, f, B, no)
    return dict(l1=l1, l2=l2, G=g, L=Lval, converged=conv, iterations=it + 1)


def one_body_response(lam, X, no):
    """dEcorr for a one-body perturbation f -> f + X (X symmetric, MO basis),
    at fixed orbitals / amplitudes / lambdas."""
    o, v = slice(0, no), slice(no, None)
    G = lam['G']
    return np.sum(G['fov'] * X[o, v]) + np.sum(G['foo'] * X[o, o]) \
        + np.sum(G['fvv'] * X[v, v])


def correlation_density(lam, no, nso):
    """Symmetrised correlation part of the 1-RDM in the MO (QP) basis
    (reference part = identity on the occupied block is NOT included)."""
    G = lam['G']
    rho = np.zeros((nso, nso))
    rho[:no, no:] = 0.5 * G['fov']
    rho[no:, :no] = 0.5 * G['fov'].T
    rho[:no, :no] = 0.5 * (G['foo'] + G['foo'].T)
    rho[no:, no:] = 0.5 * (G['fvv'] + G['fvv'].T)
    return rho


# --------------------------------------------------------------------------
# 2-RDM (and consistent 1-RDM) from the Lagrangian
# --------------------------------------------------------------------------
# L is linear in (h, A) at fixed (t, lambda), and L = Ecorr at convergence, so
#     Etot = sum_pq h_pq rho_pq + 1/4 sum_pqrs A_pqrs Gamma_pqrs ,
#     rho   = rho_ref + rho_corr ,  Gamma = Gamma_ref + Gamma_corr ,
# with  H = sum h_pq p+q + 1/4 sum A_pqrs p+q+sr ,  Gamma_pqrs = <p+q+sr>.
# f = h + sum_i A[p,i,q,i] makes dL/dA contain the rho_ref x rho_corr cross
# terms automatically.

_SLICES = dict(oooo='oooo', ooov='ooov', oovo='oovo', oovv='oovv',
               vovv='vovv', ovvv='ovvv', ovvo='ovvo', ovov='ovov',
               ovoo='ovoo', vvvo='vvvo', vvvv='vvvv')


def _sym8(G):
    """Project on the symmetries of A: antisym in (pq), (rs), and A_pqrs=A_rspq."""
    X = G - G.transpose(1, 0, 2, 3) - G.transpose(0, 1, 3, 2) \
        + G.transpose(1, 0, 3, 2)
    return (X + X.transpose(2, 3, 0, 1)) / 8.0


def rdm2_mo(t1, t2, lam, f, A, no):
    """Correlation parts (rho_corr, Gamma_corr) in the MO (QP) basis.
    rho_corr is symmetrised.  Gamma_corr has the symmetries of A."""
    nso = f.shape[0]
    o, v = slice(0, no), slice(no, None)
    sl = {'o': o, 'v': v}
    B0 = blocks(A, no)
    Bn = {k: Node(B0[k].copy()) for k in B0}
    leaves = dict(t1=Node(t1), t2=Node(t2), fov=Node(f[o, v].copy()),
                  foo=Node(f[o, o].copy()), fvv=Node(f[v, v].copy()))
    L = lagrangian(leaves['t1'], leaves['t2'], lam['l1'], lam['l2'],
                   leaves['fov'], leaves['foo'], leaves['fvv'], Bn)
    backward(L)
    zero = lambda n: np.zeros_like(n.v) if n.g is None else n.g
    G = np.zeros((nso,) * 4)
    for k, tag in _SLICES.items():
        G[tuple(sl[c] for c in tag)] += zero(Bn[k])
    Gf = dict(fov=zero(leaves['fov']), foo=zero(leaves['foo']),
              fvv=zero(leaves['fvv']))
    for i in range(no):                       # f_pq = h_pq + sum_i A[p,i,q,i]
        G[o, i, v, i] += Gf['fov']
        G[o, i, o, i] += Gf['foo']
        G[v, i, v, i] += Gf['fvv']
    gam = 4.0 * _sym8(G)
    rho = np.zeros((nso, nso))
    rho[:no, no:] = 0.5 * Gf['fov']
    rho[no:, :no] = 0.5 * Gf['fov'].T
    rho[:no, :no] = 0.5 * (Gf['foo'] + Gf['foo'].T)
    rho[no:, no:] = 0.5 * (Gf['fvv'] + Gf['fvv'].T)
    return rho, gam, float(_v(L))


def rdm_ref(no, nso):
    rho = np.zeros((nso, nso))
    rho[:no, :no] = np.eye(no)
    g = np.einsum('pr,qs->pqrs', rho, rho)
    return rho, g - g.transpose(0, 1, 3, 2)


def energy_from_rdms(h, A, rho, gam):
    return np.sum(h * rho) + 0.25 * np.sum(A * gam)
