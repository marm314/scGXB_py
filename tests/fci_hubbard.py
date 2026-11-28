#!/usr/bin/env python3
"""Exact (Lanczos) ground state of the Hubbard model, Nup x Ndn sector."""
import itertools, sys, os
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import bccsd_hubbard as bc


def fci_energy(Lx, Ly, nup, ndn, U, t=1.0, k=1):
    n = Lx * Ly
    h = bc.hubbard_hopping(Lx, Ly, t)
    def sector(ne):
        states = [sum(1 << i for i in c) for c in itertools.combinations(range(n), ne)]
        return states, {s: i for i, s in enumerate(states)}
    def hop(states, index):
        rows, cols, vals = [], [], []
        for s in states:
            for i in range(n):
                if not (s >> i) & 1:
                    continue
                for j in range(n):
                    if h[i, j] == 0 or (s >> j) & 1:
                        continue
                    s2 = s ^ (1 << i) ^ (1 << j)
                    lo, hi = min(i, j), max(i, j)
                    sign = -1.0 if bin(s & (((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1))).count('1') % 2 else 1.0
                    rows.append(index[s2]); cols.append(index[s]); vals.append(h[i, j] * sign)
        m = len(states)
        return sp.csr_matrix((vals, (rows, cols)), shape=(m, m))
    su, iu = sector(nup)
    sd, idn = (su, iu) if ndn == nup else sector(ndn)
    Hu, Hd = hop(su, iu), hop(sd, idn)
    dia = np.array([[bin(a & b).count('1') for b in sd] for a in su], float).ravel()
    H = sp.kron(Hu, sp.identity(len(sd))) + sp.kron(sp.identity(len(su)), Hd) + sp.diags(U * dia)
    w = eigsh(H.tocsr(), k=k, which='SA', tol=1e-10)[0]
    return np.sort(w)


if __name__ == '__main__':
    Lx, Ly, nu, nd = (int(a) for a in sys.argv[1:5])
    for U in (float(a) for a in sys.argv[5:]):
        print(U, fci_energy(Lx, Ly, nu, nd, U)[0])
