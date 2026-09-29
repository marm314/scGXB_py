#!/usr/bin/env python

"""
Convert a scgwb_hubbard.py --restart checkpoint into a scgw_hubbard.py
--restart checkpoint, by taking only the "he" (normal, particle-hole)
block -- the one scGW itself tracks.

Why this is exact, not approximate: scgwb_hubbard.py's Chi0 is
Chi0 = -2*(he-he term) + sign_XoB*(hh-ee term), and its Sigma_c he
block is Sc_he = -sandwich(G_he) with coefficient 1 (see its own
module docstring and scgw_hubbard.py's analogous Pi/Sigma_c formulas).
Whenever Panom==0 exactly, the hh/ee Green's function blocks vanish,
so the hh-ee term drops out of Chi0 identically, and Chi0/Sigma_c's he
block reduces to EXACTLY scGW's own Pi/Sigma_c formula (same B, same
G_he=G_normal, same resulting Wc). Both files also share the same
site/AO-basis restart convention and the same nelec normalization
(scGWB's P and scGW's gamma_ao are both the full, both-spin density,
Tr=nelec) -- see each file's own --restart help.

Usage:
    python3 convert_scgwb_restart_to_scgw.py scgwb_ckpt.npz scgw_ckpt.npz
"""

import sys

import numpy as np

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: convert_scgwb_restart_to_scgw.py <scgwb_ckpt.npz> <scgw_ckpt.npz>")

    in_path, out_path = sys.argv[1], sys.argv[2]
    ckpt = np.load(in_path)

    P = ckpt["P"]
    n = P.shape[0]
    Sigma_c_re_nambu = ckpt["Sigma_c_re"]
    Sigma_c_im_nambu = ckpt["Sigma_c_im"]

    gamma_ao = P
    Sigma_c_ao_re = Sigma_c_re_nambu[:, :n, :n]
    Sigma_c_ao_im = Sigma_c_im_nambu[:, :n, :n]

    np.savez(out_path, gamma_ao=gamma_ao,
             Sigma_c_ao_re=Sigma_c_ao_re, Sigma_c_ao_im=Sigma_c_ao_im,
             iwF_im=ckpt["iwF_im"], beta=ckpt["beta"], nelec=ckpt["nelec"],
             converged=ckpt["converged"])

    print(f"Converted {in_path} (scGWB, he block, n={n}) -> {out_path} "
          f"(scGW-compatible restart checkpoint). "
          f"||Panom|| in source = {np.linalg.norm(ckpt['Panom']):.3e}, "
          f"nelec={float(ckpt['nelec']):.4g}, beta={float(ckpt['beta']):.4g}, "
          f"converged={bool(ckpt['converged'])}.")
