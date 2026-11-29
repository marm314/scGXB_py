#!/usr/bin/env python3
"""U-scan of the RELAXED BMP2 density with <N> fixed by Delta_mu (as in BCCSD).

QuAcK RHFB gives the HFB at mu0.  For every U, mu is varied (python SCF at fixed
mu started from the QuAcK density) until the relaxed BMP2 <N> = N_target; the
relaxed density (bmp2_rdm.bmp2_rdm_relaxed, H - mu N) then gives kappa^2.
Writes one CSV row per U (resumable).
  python3 scan_bmp2_relaxed.py --lattice 2x8 --work <dir> --out f.csv
"""
import argparse, csv, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bccsd_hubbard as bc
import scan_bccsd_quack as sq
import bmp2_rdm as br


def at_mu(h, U, hfb0, mu):
    s, dn = br.scf_fixed_mu(h, U, hfb0, mu)
    return s, dn, br.bmp2_rdm_relaxed(s)


def fit(h, U, hfb0, ntarget, tol=1e-4, maxit=15):
    mu0 = hfb0['mu']
    pts = []
    mu = mu0
    for it in range(maxit):
        s, dn, r = at_mu(h, U, hfb0, mu)
        pts.append((mu, r['N_rel'] - ntarget))
        if abs(pts[-1][1]) < tol:
            return mu, s, dn, r, it + 1
        if len(pts) == 1:
            mu = mu0 - 0.05 * np.sign(pts[0][1])
        else:
            (m1, f1), (m2, f2) = pts[-2], pts[-1]
            step = -f2 * (m2 - m1) / (f2 - f1) if f2 != f1 else -0.02 * np.sign(f2)
            mu = m2 + float(np.clip(step, -0.3, 0.3))
    return mu, s, dn, r, maxit


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lattice', choices=list(sq.LATT), required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--work', required=True)
    p.add_argument('--umin', type=float, default=-5.0)
    p.add_argument('--umax', type=float, default=0.0)
    p.add_argument('--du', type=float, default=0.1)
    a = p.parse_args()
    cfg = sq.LATT[a.lattice]
    nel = cfg['nelec']
    sq.prepare(a.work, cfg['tmpl'])
    h = bc.hubbard_hopping(*cfg['L'])
    fields = ['U/t', 'mu_HFB', 'Dmu', 'N_rel', 'k2_HFB', 'k2_rel', 'Ec_BMP2',
              'E_H_rel', 'iters', 'scf_err', 'seconds']
    done = set()
    if os.path.exists(a.out):
        done = {round(float(r['U/t']), 4) for r in csv.DictReader(open(a.out))}
    new = not os.path.exists(a.out)
    fh = open(a.out, 'a', newline='')
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()
    for U in np.round(np.arange(a.umin, a.umax + 1e-9, a.du), 4)[::-1]:
        if round(float(U), 4) in done:
            continue
        t0 = time.time()
        hb, _ = sq.run_quack(a.work, float(U))
        hfb0 = bc.hfb_from_quack(h, float(U), hb)
        if hfb0['kappa'] < 1e-6:      # normal state: no pairing
            row = dict(mu_HFB=hfb0['mu'], Dmu=0.0, N_rel=hfb0['N'], k2_rel=0.0,
                       Ec_BMP2=np.nan, E_H_rel=np.nan, iters=0, scf_err=0.0)
        else:
            mu, s, dn, r, its = fit(h, float(U), hfb0, nel)
            row = dict(mu_HFB=hfb0['mu'], Dmu=mu - hfb0['mu'], N_rel=r['N_rel'],
                       k2_rel=r['kappa2_rel'], Ec_BMP2=r['Ec'], E_H_rel=r['E_H_rel'],
                       iters=its, scf_err=dn)
        row.update({'U/t': float(U), 'k2_HFB': hfb0['kappa'] ** 2,
                    'seconds': round(time.time() - t0, 1)})
        w.writerow(row)
        fh.flush()
        print({k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v)
               for k, v in row.items()}, flush=True)


if __name__ == '__main__':
    main()
