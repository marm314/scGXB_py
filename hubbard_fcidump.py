#!/usr/bin/env python

"""
hubbard_fcidump.py -- write an FCIDUMP-like integral file for the 2D Hubbard
model on a row_sites x col_sites square lattice with periodic boundary
conditions (PBC), including nearest-neighbor hopping t and second-nearest-
neighbor (diagonal) hopping t'.

Lattice / site numbering
------------------------
Sites are laid out row-major on a (row_sites x col_sites) torus and numbered
1..N (N = row_sites*col_sites), 1-based as in standard FCIDUMP files, so that
index 0 is unambiguously available as the "unused" placeholder:

    site(row, col) = row*col_sites + col + 1,   row in [0,row_sites),
                                                 col in [0,col_sites)

Nearest neighbors  (right/left, up/down)      -> hopping t
Next-nearest neighbors (the 4 diagonals)      -> hopping t'
Both are wrapped with PBC (row/col taken mod row_sites/col_sites), and each
bond is written exactly once (i > j), including in the degenerate case where
a lattice dimension equals 2 (there PBC folds a direction onto its own
opposite and the bond is still only written once, not doubled).

Output format
-------------
Every line has the form

    i_site  j_site  k_site  l_site   Value

* Two-body (Hubbard U) lines:  i_site=j_site=k_site=l_site = site index,
  Value = U            (on-site term U n_up n_dn, one line per site)
* One-body (hopping) lines:    k_site = l_site = 0,
  Value = -t   (nearest neighbors)  or  -tiprime (next-nearest neighbors),
  written for i_site > j_site (h is real symmetric; the reader is expected
  to symmetrize h_ji = h_ij)
* A trailing core-energy line 0 0 0 0  Value=core_energy (default 0.0) is
  written last, as in a standard FCIDUMP.

A minimal &FCI ... &END header (NORB, NELEC, MS2, ORBSYM, ISYM) is prepended
so the file also parses as a normal FCIDUMP.
"""

import argparse


def site_index(row, col, row_sites, col_sites):
    """1-based site index for (row, col), with PBC wrap-around."""
    r = row % row_sites
    c = col % col_sites
    return r * col_sites + c + 1


def build_lattice_bonds(row_sites, col_sites):
    """
    Return (nn_bonds, nnn_bonds): sorted lists of (i, j) 1-based site-index
    pairs with i > j, for nearest-neighbor and next-nearest-neighbor
    (diagonal) bonds respectively, each bond deduplicated under PBC.
    """
    nn, nnn = set(), set()

    for row in range(row_sites):
        for col in range(col_sites):
            i = site_index(row, col, row_sites, col_sites)

            # nearest neighbors: stepping right and down is enough to
            # generate every edge exactly once (left/up are the same
            # edges seen from the other endpoint); PBC duplicates that
            # can arise when a dimension equals 2 collapse via the set.
            for dr, dc in ((0, 1), (1, 0)):
                j = site_index(row + dr, col + dc, row_sites, col_sites)
                if j != i:
                    nn.add((max(i, j), min(i, j)))

            # next-nearest (diagonal) neighbors: down-right and down-left
            for dr, dc in ((1, 1), (1, -1)):
                j = site_index(row + dr, col + dc, row_sites, col_sites)
                if j != i:
                    nnn.add((max(i, j), min(i, j)))

    return sorted(nn), sorted(nnn)


def write_fcidump(filename, row_sites, col_sites, U, t, tiprime,
                   nelec=None, ms2=0, core_energy=0.0):
    """Write the FCIDUMP-like file for the given Hubbard parameters."""
    n_sites = row_sites * col_sites
    if nelec is None:
        nelec = n_sites  # half filling by default

    nn_bonds, nnn_bonds = build_lattice_bonds(row_sites, col_sites)

    with open(filename, "w") as f:
        # --- minimal FCIDUMP-style header ---
        f.write(f" &FCI NORB={n_sites},NELEC={nelec},MS2={ms2},\n")
        f.write("  ORBSYM=" + ",".join(["1"] * n_sites) + ",\n")
        f.write("  ISYM=1,\n")
        f.write(" &END\n")

        # --- two-body: on-site Hubbard U, (i i | i i) = U ---
        for i in range(1, n_sites + 1):
            f.write(f"{i:6d} {i:6d} {i:6d} {i:6d} {U:20.12f}\n")

        # --- one-body: nearest- and next-nearest-neighbor hopping ------------
        # For small/degenerate lattice dimensions (e.g. a 1x2 dimer), a
        # "diagonal" bond can land on the SAME site pair as a nearest-
        # neighbor one (PBC wraps both directions onto it). Writing that as
        # two separate lines for the same (i,j) would have the reader's
        # h1e[p,q]=val overwrite -t with -t' (or vice versa) instead of
        # combining them -- merge into one line per unique pair instead, so
        # overlapping bonds add (h_ij = -t - t') rather than clobber.
        h_nn  = -t + 0.0        # "+ 0.0" avoids a cosmetic "-0.000..." at 0
        h_nnn = -tiprime + 0.0
        bonds = {}
        for i, j in nn_bonds:
            bonds[(i, j)] = bonds.get((i, j), 0.0) + h_nn
        for i, j in nnn_bonds:
            bonds[(i, j)] = bonds.get((i, j), 0.0) + h_nnn
        for i, j in sorted(bonds):
            f.write(f"{i:6d} {j:6d} {0:6d} {0:6d} {bonds[(i, j)]:20.12f}\n")

        # --- core energy ---
        f.write(f"{0:6d} {0:6d} {0:6d} {0:6d} {core_energy:20.12f}\n")

    return n_sites, len(nn_bonds), len(nnn_bonds)


def main():
    parser = argparse.ArgumentParser(
        description="Write an FCIDUMP-like file for the 2D Hubbard model "
                    "(row_sites x col_sites, periodic boundary conditions)."
    )
    parser.add_argument("--row_sites", type=int, required=True,
                        help="Number of rows of the lattice.")
    parser.add_argument("--col_sites", type=int, required=True,
                        help="Number of columns of the lattice.")
    parser.add_argument("--U", type=float, required=True,
                        help="On-site Hubbard interaction U.")
    parser.add_argument("--t", type=float, required=True,
                        help="Nearest-neighbor hopping amplitude.")
    parser.add_argument("--tiprime", type=float, default=0.0,
                        help="Second-nearest-neighbor (diagonal) hopping "
                             "amplitude (default: 0.0).")
    parser.add_argument("--nelec", type=int, default=None,
                        help="Number of electrons (default: half filling, "
                             "i.e. one electron per site).")
    parser.add_argument("--ms2", type=int, default=0,
                        help="2*Sz value written in the header (default: 0).")
    parser.add_argument("--core_energy", type=float, default=0.0,
                        help="Constant/core energy term (default: 0.0).")
    parser.add_argument("-o", "--output", default="FCIDUMP",
                        help="Output filename (default: FCIDUMP).")
    args = parser.parse_args()

    n_sites, n_nn, n_nnn = write_fcidump(
        args.output, args.row_sites, args.col_sites,
        args.U, args.t, args.tiprime,
        nelec=args.nelec, ms2=args.ms2, core_energy=args.core_energy,
    )
    print(f"Wrote {args.output}: {args.row_sites}x{args.col_sites} lattice "
          f"({n_sites} sites), U={args.U}, t={args.t}, tiprime={args.tiprime}, "
          f"PBC -> {n_nn} nearest-neighbor bonds, {n_nnn} diagonal bonds.")


if __name__ == "__main__":
    main()
