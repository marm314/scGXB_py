"""Finite-difference check of the relaxed BMP2 density (Hellmann-Feynman): dE_Omega/d(eps)
for a one-body perturbation eps*O (HFB re-converged at fixed mu) vs Tr(O D) with the HFB,
unrelaxed and relaxed densities.  usage: python3 check_relaxed_fd.py 2x8 -5 -3"""
import sys, tempfile, numpy as np
sys.path.insert(0, '.')
import bccsd_hubbard as bc, scan_bccsd_quack as sq, bmp2_rdm as br

def e_omega(hfb0, O, eps, mu):
    """E_Omega(eps) = E_HFB[h+eps O] - mu N + E2, HFB re-converged at fixed mu."""
    n = hfb0['nocc']
    h1 = hfb0['h1'] + eps * O
    A, const, Z = hfb0['A'], hfb0['const'], hfb0['Z']
    D = hfb0['D']
    for it in range(2000):
        F = h1 + bc.gamma(A, D)
        _, C, Dn = bc._occupy(F - mu * Z, n, n)
        dn = np.linalg.norm(Dn - D); D = 0.5 * D + 0.5 * Dn
        if dn < 1e-13: break
    F = h1 + bc.gamma(A, D)
    eps_, C, D = bc._occupy(F - mu * Z, n, n)
    E = bc.hf_energy(h1, A, D, const)
    s = dict(hfb0); s.update(h1=h1, C=C, D=D, E=E, eps=eps_, N=n + np.sum(Z * D))
    b = bc.BCCSD(s, 'number')
    f = b.base_fock(0.0); no = b.no
    ee = np.diag(f); o, v = slice(0, no), slice(no, None)
    g = b.A_mo[o, o, v, v]
    D4 = (ee[o, None, None, None] + ee[None, o, None, None] - ee[None, None, v, None] - ee[None, None, None, v])
    return E - mu * s['N'] + 0.25 * np.sum(g * g / D4), dn, np.linalg.norm(f[o, v])

lat = sys.argv[1]
cfg = sq.LATT[lat]; S = tempfile.mkdtemp(prefix='bmp2fd_' + lat + '_')
sq.prepare(S, cfg['tmpl']); h = bc.hubbard_hopping(*cfg['L'])
for U in map(float, sys.argv[2:]):
    hb, _ = sq.run_quack(S, U); hfb = bc.hfb_from_quack(h, U, hb)
    n = hfb['nocc']; mu = hfb['mu']
    r = br.bmp2_rdm_relaxed(hfb)
    Dh, Du, Dr = hfb['D'], r['D_site'], r['D_site_rel']
    # perturbation 1: one anomalous element; 2: pattern of the HFB kappa block
    O1 = np.zeros_like(Dh); O1[0, n] = O1[n, 0] = 1.0
    O2 = np.zeros_like(Dh); O2[:n, n:] = Dh[:n, n:]; O2 = O2 + O2.T
    print(f'--- {lat} U={U}  N_hfb={hfb["N"]:.4f}  k2 hfb/unrel/rel = {hfb["kappa"]**2:.4f} {r["kappa2"]:.4f} {r["kappa2_rel"]:.4f}')
    for name, O in (('O1 single kappa elem', O1), ('O2 kappa pattern', O2)):
        e = 1e-4
        Ep, d1, f1 = e_omega(hfb, O, e, mu); Em, d2, f2 = e_omega(hfb, O, -e, mu)
        fd = (Ep - Em) / (2 * e)
        print(f'  {name}: dE/deps FD = {fd:+.6f} | Tr(O D_hfb) {np.sum(O*Dh):+.6f}  unrel {np.sum(O*Du):+.6f}  rel {np.sum(O*Dr):+.6f}   (scf {d1:.1e}, fov {f1:.1e})')
