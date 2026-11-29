#!/usr/bin/env python3
"""Compare the python BMP2 (scan_bmp2_quack.bmp2) with QuAcK's BMP2 (doMP2 with RHFB).
usage: python3 compare_bmp2_quack.py <lattice 2x8|4x4> <workdir> U1 [U2 ...]"""
import os, re, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bccsd_hubbard as bc, scan_bccsd_quack as sq
from scan_bmp2_quack import bmp2

lat, work, Us = sys.argv[1], sys.argv[2], [float(u) for u in sys.argv[3:]]
cfg = sq.LATT[lat]
sq.prepare(work, cfg['tmpl'])
mf = os.path.join(work, 'input/methods')
m = open(mf).read().split('\n')
m[3] = '  T   F'                      # enable MP2 (-> BMP2 with RHFB)
open(mf, 'w').write('\n'.join(m))
h = bc.hubbard_hopping(*cfg['L'])
print(f"{'U/t':>6} {'Ec_QuAcK':>16} {'Ec_python':>16} {'diff':>10}")
for U in Us:
    hb, _ = sq.run_quack(work, U)
    res = subprocess.run([sq.QUACK, work], cwd=work, capture_output=True, text=True,
                         env=dict(os.environ, LC_ALL='C.UTF-8')).stdout
    mm = re.findall(r'BMP2 correlation energy =\s*(-?\d+\.\d+)', res)
    eq = float(mm[-1]) if mm else np.nan
    ep = bmp2(bc.hfb_from_quack(h, U, hb))[0]
    print(f"{U:6.2f} {eq:16.10f} {ep:16.10f} {ep-eq:10.2e}", flush=True)
