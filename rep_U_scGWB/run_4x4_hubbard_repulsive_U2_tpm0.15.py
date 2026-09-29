#!/usr/bin/env python

"""
Example: write the FCIDUMP-like file for a 4x4 (16-site) 2D REPULSIVE
Hubbard lattice with periodic boundary conditions, nearest-neighbor
hopping t AND diagonal (next-nearest-neighbor) hopping tiprime.

Parameters: row_sites = col_sites = 4, U = +2, t = 1, tiprime = -0.15
(NEGATIVE -- note the sign, unlike the tiprime=+0.25 case elsewhere in
this directory).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hubbard_fcidump import write_fcidump

ROW_SITES = 4
COL_SITES = 4
U = 2.0
T = 1.0
TIPRIME = -0.15

OUTPUT = os.path.join(os.path.dirname(__file__), "FCIDUMP_repulsive_U2_tpm0.15")

if __name__ == "__main__":
    n_sites, n_nn, n_nnn = write_fcidump(
        OUTPUT, ROW_SITES, COL_SITES, U, T, TIPRIME
    )
    print(f"Wrote {OUTPUT}: {ROW_SITES}x{COL_SITES} lattice ({n_sites} sites), "
          f"U={U}, t={T}, tiprime={TIPRIME}, "
          f"{n_nn} nearest-neighbor bonds, {n_nnn} diagonal bonds.")
