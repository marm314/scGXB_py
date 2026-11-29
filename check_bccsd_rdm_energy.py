#!/usr/bin/env python3
"""Check that the BCCSD (Lambda) 1-/2-RDM reproduce the CC energy.
For convention 'number' (Omega = H - mu_tot N, mu_tot = mu_HFB + Dmu):
  E_H[rho,Gamma] - mu_tot <N>  ==  E_HFB - mu_tot N_Phi + E_corr,CC
(also reports the residual of E_H itself and <N>_Lambda vs the response <N>).
usage: python3 check_bccsd_rdm_energy.py 2x8 -5 -3"""
import sys, tempfile
import numpy as np
sys.path.insert(0, '.')
import bccsd_hubbard as bc, scan_bccsd_quack as sq
lat = sys.argv[1]
cfg = sq.LATT[lat]
S = tempfile.mkdtemp(prefix='bccsdchk_' + lat + '_')
sq.prepare(S, cfg['tmpl']); h = bc.hubbard_hopping(*cfg['L'])
print(f"{'U/t':>5} {'Dmu':>9} {'N_rdm':>9} {'E_Om(rdm)':>15} {'E_Om(CC)':>15} {'diff':>9} {'E_H(rdm)':>14} {'E_HFB+Ecorr':>14}")
for U in map(float, sys.argv[2:]):
    hb, _ = sq.run_quack(S, U)
    hfb = bc.hfb_from_quack(h, U, hb)
    b = bc.BCCSD(hfb, 'number')
    dmu_fit, nerr = b.fit_dmu(cfg['nelec'])
    for dmu in (0.0, dmu_fit):
        r = b.rdms(dmu)
        mt = hfb['mu'] + dmu
        e_om_rdm = r['E_H'] - mt * r['N']
        e_om_cc = hfb['E'] - mt * hfb['N'] + r['e_corr']
        print(f"{U:5.1f} {dmu:9.5f} {r['N']:9.5f} {e_om_rdm:15.10f} {e_om_cc:15.10f} {e_om_rdm-e_om_cc:9.1e} {r['E_H']:14.8f} {hfb['E']+r['e_corr']:14.8f}", flush=True)
