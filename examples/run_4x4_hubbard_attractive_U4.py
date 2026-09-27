#!/usr/bin/env python

"""
Example: write the FCIDUMP-like file for a 4x4 (16-site) 2D attractive
Hubbard lattice with periodic boundary conditions, nearest-neighbor hopping
only, at a STRONGER attraction than run_4x4_hubbard_attractive.py.

Parameters: row_sites = col_sites = 4, U = -4, t = 1, tiprime = 0.

Why U=-4 and not -2: at nelec=10 (away from half filling, single-particle
gap = 2.0), U=-2 is not strong enough to overcome that gap and rhfb.py's
pairing relaxes to exactly zero (reduces to plain RHF). U=-4 does overcome
it -- see run_rhfb_4x4_attractive_U4.py.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hubbard_fcidump import write_fcidump

ROW_SITES = 4
COL_SITES = 4
U = -4.0
T = 1.0
TIPRIME = 0.0

OUTPUT = os.path.join(os.path.dirname(__file__), "FCIDUMP_attractive_U4")

if __name__ == "__main__":
    n_sites, n_nn, n_nnn = write_fcidump(
        OUTPUT, ROW_SITES, COL_SITES, U, T, TIPRIME
    )
    print(f"Wrote {OUTPUT}: {ROW_SITES}x{COL_SITES} lattice ({n_sites} sites), "
          f"U={U}, t={T}, tiprime={TIPRIME}, "
          f"{n_nn} nearest-neighbor bonds, {n_nnn} diagonal bonds.")
