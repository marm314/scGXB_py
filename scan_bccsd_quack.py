#!/usr/bin/env python3
"""U-scan of BCCSD with QuAcK's RHFB as the HFB reference (Hubbard 2x8 / 4x4).

For every U: write a QuAcK-format FCIDUMP, run QuAcK (RHF + RHFB), read the
converged HFB from `hfb_bin`, then run BCCSD (convention 'number' = H - mu N
by default; 'jt' = QP-spectrum shift of the JT data).  One CSV row per U is
appended immediately.

  python3 scan_bccsd_quack.py --lattice 2x8 --out scan_2x8_number.csv
Needs the QuAcK binary and a template directory (input/, int/, mol/, FCIDUMP)
of the same lattice, e.g. quack/attractive_hubbard/16sites_rectangle (2x8,
3+3 e) or .../16sites (4x4, 5+5 e).
"""
import argparse, csv, os, re, shutil, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bccsd_hubbard as bc

QUACK = os.path.expanduser('~/Installers/Quack/QuAcK/bin/QuAcK')
QDIR = os.path.expanduser('~/TITOU/HFB/quack/attractive_hubbard')
LATT = {'2x8': dict(L=(2, 8), nelec=6, tmpl=QDIR + '/16sites_rectangle'),
        '4x4': dict(L=(4, 4), nelec=10, tmpl=QDIR + '/16sites')}


def prepare(workdir, tmpl):
    os.makedirs(workdir, exist_ok=True)
    for d in ('input', 'int', 'mol', 'basis', 'cap_data'):
        src = os.path.join(tmpl, d)
        dst = os.path.join(workdir, d)
        if os.path.isdir(src) and not os.path.isdir(dst):
            shutil.copytree(src, dst)
        os.makedirs(dst, exist_ok=True)
    shutil.copy(os.path.join(tmpl, 'FCIDUMP'), os.path.join(workdir, 'FCIDUMP.tmpl'))
    # methods: RHF + HFB only
    m = open(os.path.join(workdir, 'input/methods')).read().split('\n')
    m[1] = '  T   F   F   F    T   F    F    F    F'
    open(os.path.join(workdir, 'input/methods'), 'w').write('\n'.join(m))


def run_quack(workdir, U):
    lines = []
    for l in open(os.path.join(workdir, 'FCIDUMP.tmpl')):
        p = l.split()
        if len(p) == 5 and p[1] == p[2] == p[3] == p[4] and p[1] != '0':
            l = f"  {U:.8f} {int(p[1]):4d} {int(p[2]):4d} {int(p[3]):4d} {int(p[4]):4d}\n"
        lines.append(l)
    open(os.path.join(workdir, 'FCIDUMP'), 'w').write(''.join(lines))
    hb = os.path.join(workdir, 'hfb_bin')
    if os.path.exists(hb):
        os.remove(hb)
    out = subprocess.run([QUACK, workdir], cwd=workdir, capture_output=True,
                         text=True, env=dict(os.environ, LC_ALL='C.UTF-8')).stdout
    m = re.findall(r'HFB\s+energy =\s*(-?\d+\.\d+)', out)
    return hb, (float(m[-1]) if m else np.nan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lattice', choices=list(LATT), required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--work', required=True, help='scratch dir for QuAcK runs')
    p.add_argument('--convention', choices=['number', 'jt'], default='number')
    p.add_argument('--umin', type=float, default=-5.0)
    p.add_argument('--umax', type=float, default=0.0)
    p.add_argument('--du', type=float, default=0.1)
    a = p.parse_args()
    cfg = LATT[a.lattice]
    Lx, Ly = cfg['L']
    nel = cfg['nelec']
    prepare(a.work, cfg['tmpl'])
    h = bc.hubbard_hopping(Lx, Ly)
    done = set()
    if os.path.exists(a.out):
        done = {round(float(r['U/t']), 4) for r in csv.DictReader(open(a.out))}
    fields = ['U/t', 'E_HFB_quack', 'E_HFB', 'k2_HFB', 'E_BCCSD', 'Dmu', 'k2_CC',
              'N_err', 'cc_conv', 'lam_conv', 'seconds']
    new = not os.path.exists(a.out)
    fh = open(a.out, 'a', newline='')
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()
    Us = np.round(np.arange(a.umin, a.umax + 1e-9, a.du), 4)
    for U in Us[::-1] if a.umin < 0 else Us:     # from U=0 toward strong coupling
        if round(float(U), 4) in done:
            continue
        t0 = time.time()
        hb, eq = run_quack(a.work, float(U))
        hfb = bc.hfb_from_quack(h, float(U), hb)
        bcc = bc.BCCSD(hfb, a.convention)
        dmu, nerr = bcc.fit_dmu(nel)
        res, lam = bcc.lambda_state(dmu)
        _, kcc, Ncc = bcc.density(lam)
        row = {'U/t': float(U), 'E_HFB_quack': eq, 'E_HFB': hfb['E'],
               'k2_HFB': hfb['kappa'] ** 2, 'E_BCCSD': hfb['E'] + res['e_corr'],
               'Dmu': dmu, 'k2_CC': kcc ** 2, 'N_err': nerr,
               'cc_conv': res['converged'], 'lam_conv': lam['converged'],
               'seconds': round(time.time() - t0, 1)}
        w.writerow(row)
        fh.flush()
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == '__main__':
    main()
