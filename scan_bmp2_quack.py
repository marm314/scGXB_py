#!/usr/bin/env python3
"""U-scan of Bogoliubov MP2 (BMP2) on top of QuAcK's RHFB (Hubbard 2x8 / 4x4).

Same workflow as scan_bccsd_quack.py: for every U write a QuAcK FCIDUMP, run
QuAcK (RHF + RHFB), read the converged HFB from `hfb_bin`, then compute BMP2.

BMP2 = second-order perturbation theory in the HFB quasiparticle basis,
    Ec = -1/24 sum_{k1..k4} Omega40(k1k2k3k4) Omega04(k3k4k1k2) / (E1+E2+E3+E4)
(src/MP/BMP2.f90).  In the particle-hole transformed picture of bccsd_hubbard
the HFB vacuum is a Slater determinant of canonical QP orbitals and this is
the usual spin-orbital MP2:
    Ec = 1/4 sum_{ijab} |<ij||ab>|^2 / (e_i + e_j - e_a - e_b).
Also reports the BCCSD-like first-order doubles amplitude check and kappa^2.

  python3 scan_bmp2_quack.py --lattice 2x8 --work /tmp/w28 --out bmp2_2x8.csv
"""
import argparse, csv, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bccsd_hubbard as bc
import scan_bccsd_quack as sq
from bmp2_rdm import bmp2_rdm


def bmp2(hfb, tol_fov=1e-6):
    """BMP2 correlation energy from an HFB reference dict (bc.hfb_from_quack)."""
    b = bc.BCCSD(hfb, 'number')
    f = b.base_fock(0.0)               # H - mu_HFB N in the QP basis
    no = b.no
    o, v = slice(0, no), slice(no, None)
    eps = np.diag(f)
    fov = np.linalg.norm(f[o, v])
    offd = np.linalg.norm(f - np.diag(eps))
    g = b.A_mo[o, o, v, v]
    D = (eps[o, None, None, None] + eps[None, o, None, None]
         - eps[None, None, v, None] - eps[None, None, None, v])
    ec = 0.25 * np.sum(g * g / D)
    return ec, fov, offd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lattice', choices=list(sq.LATT), required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--work', required=True, help='scratch dir for QuAcK runs')
    p.add_argument('--umin', type=float, default=-5.0)
    p.add_argument('--umax', type=float, default=0.0)
    p.add_argument('--du', type=float, default=0.1)
    a = p.parse_args()
    cfg = sq.LATT[a.lattice]
    Lx, Ly = cfg['L']
    sq.prepare(a.work, cfg['tmpl'])
    h = bc.hubbard_hopping(Lx, Ly)
    done = set()
    if os.path.exists(a.out):
        done = {round(float(r['U/t']), 4) for r in csv.DictReader(open(a.out))}
    fields = ['U/t', 'E_HFB_quack', 'E_HFB', 'k2_HFB', 'Ec_BMP2', 'E_BMP2', 'k2_BMP2', 'N_BMP2',
              'fov', 'f_offdiag', 'seconds']
    new = not os.path.exists(a.out)
    fh = open(a.out, 'a', newline='')
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()
    Us = np.round(np.arange(a.umin, a.umax + 1e-9, a.du), 4)
    for U in Us[::-1] if a.umin < 0 else Us:
        if round(float(U), 4) in done:
            continue
        t0 = time.time()
        hb, eq = sq.run_quack(a.work, float(U))
        hfb = bc.hfb_from_quack(h, float(U), hb)
        ec, fov, offd = bmp2(hfb)
        r = bmp2_rdm(hfb)      # unrelaxed density, H - mu N, Dmu = 0
        row = {'U/t': float(U), 'E_HFB_quack': eq, 'E_HFB': hfb['E'],
               'k2_HFB': hfb['kappa'] ** 2, 'Ec_BMP2': ec,
               'E_BMP2': hfb['E'] + ec, 'k2_BMP2': r['kappa2'], 'N_BMP2': r['N'], 'fov': fov, 'f_offdiag': offd,
               'seconds': round(time.time() - t0, 1)}
        w.writerow(row)
        fh.flush()
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == '__main__':
    main()
