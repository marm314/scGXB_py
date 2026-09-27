# scGXB_py

Fully self-consistent, finite-temperature GW (scGW), in a fixed Hartree-Fock
(HF) molecular-orbital basis, using the intermediate representation (IR)
with sparse sampling (`sparse-ir`) for all imaginary-time / Matsubara
storage and transforms — for both real molecules (via PySCF) and the 2D
Hubbard model on a lattice.

## Contents

| File | What it does |
|---|---|
| `scgw_dg_v1.py` | scGW for a closed-shell molecule (PySCF `gto`/`scf`/`df`), formulated in terms of `dG = G - G_HF`. Edit the constants at the top (`ATOM`, `BASIS`, `BETA`, ...) and run. |
| `hubbard_fcidump.py` | Writes an FCIDUMP-like file for the 2D Hubbard model (`U`, `t`, `t'`, periodic boundary conditions) on a `row_sites x col_sites` lattice. |
| `scgw_hubbard.py` | scGW for a lattice Hamiltonian read from an FCIDUMP-like file. Same physics engine as `scgw_dg_v1.py`, but the molecule/AO integrals are replaced by a "custom Hamiltonian" RHF and an exact RI factorization built directly from the lattice integrals. |
| `examples/` | Ready-to-run 4x4 Hubbard lattice examples (repulsive and attractive `U`), including saved output. |

## Dependencies

```bash
pip install pyscf sparse-ir scipy numpy
```

## 1. Molecular scGW (`scgw_dg_v1.py`)

Edit the parameters block at the top of the file (atom/geometry, basis set,
`BETA`, IR accuracy, mixing, etc.), then:

```bash
python3 scgw_dg_v1.py
```

It runs RHF via PySCF, builds density-fitted RI integrals, sets up the IR
basis, and iterates the self-consistent Dyson equation, printing the total
energy, correlation energy, and natural-orbital occupations each iteration.

## 2. Generating a Hubbard lattice (`hubbard_fcidump.py`)

Writes an FCIDUMP-like file (site indices, 1-based, `i j k l Value` column
order — note this is the *opposite* column order from a standard FCIDUMP)
for a `row_sites x col_sites` square lattice with periodic boundary
conditions: nearest-neighbor hopping `t`, next-nearest/diagonal hopping
`t'`, and on-site Hubbard interaction `U` (any sign).

```bash
python3 hubbard_fcidump.py \
    --row_sites 4 --col_sites 4 \
    --U 2.0 --t 1.0 --tiprime 0.0 \
    --nelec 10 --ms2 0 -o FCIDUMP
```

Key options:
- `--U` sets the on-site interaction (positive = repulsive, negative =
  attractive — both are written the same way; whether they can be *run*
  through `scgw_hubbard.py` is a separate question, see below).
- `--nelec` sets the electron count written into the file's header
  (default: half filling, i.e. one electron per site). This is just the
  default `scgw_hubbard.py` will use — it can be overridden per run with
  `scgw_hubbard.py`'s own `--nelec` flag without regenerating the file.
- `--t`/`--tiprime` set nearest- and next-nearest-neighbor hopping
  (`h_ij = -t` / `-tiprime`).

Can also be used as a library: `from hubbard_fcidump import write_fcidump`.

## 3. Lattice scGW (`scgw_hubbard.py`)

```bash
python3 scgw_hubbard.py [FCIDUMP_FILE] [--nelec N] [--beta BETA] [--init hf|core]
```

- `FCIDUMP_FILE` (positional, optional): defaults to `FCIDUMP` in the
  current directory.
- `--nelec N`: run at `N` electrons instead of whatever `NELEC` is in the
  file (e.g. to explore fillings away from half filling without
  regenerating the Hamiltonian file). `N` may be fractional or odd (e.g.
  `10.5`) — the finite-temperature chemical-potential root-find targets
  it directly. The initial guess (RHF or core diagonalization, see
  `--init` below) still needs an even integer occupation, so it's built
  at the nearest even integer to `N` instead (an exact tie, i.e. an odd
  integer `N`, rounds down, e.g. `11` → guess built at `10`); the scGW
  loop itself still converges to the exact requested `N`.
- `--beta BETA`: inverse temperature, in units of `1/t` (default `100`).
- `--init {hf,core}`: how to build the fixed single-particle basis the
  scGW loop runs in. `hf` (default) converges RHF first; `core` just
  diagonalizes the bare one-body (hopping) Hamiltonian, skipping RHF
  entirely. The self-consistency loop rebuilds the full mean field and
  self-energy from scratch either way, so both converge to the *same*
  final scGW energy and density matrix — `core` is a consistency check
  (see `examples/run_scgw_hubbard_4x4_core_init.py`), or useful when RHF
  itself is hard to converge (e.g. a degenerate half-filled shell).

Example:

```bash
python3 scgw_hubbard.py examples/FCIDUMP --nelec 10 --beta 100
```

The self-consistency loop accelerates convergence with DIIS (a short
plain-mixing warm-up, then DIIS extrapolation of the joint `(dF,
Sigma_c)` update; falls back to plain mixing if the DIIS system is
singular) rather than plain linear mixing — typically 4-8x fewer
iterations for the same answer (verified to agree with plain mixing to
`~1e-8` on every case tested), though it does not converge anything that
plain mixing couldn't reach given enough iterations (see the attractive-
`U` note below for a case where neither does).

Output includes, per iteration, the total energy, correlation energy,
chemical potential, and self-energy/particle-number convergence
diagnostics, and at the end: the converged scGW total energy, the
Galitskii-Migdal correlation energy, natural-orbital occupations, and the
converged density matrix in the site (FCIDUMP) basis for a single spin
channel (`gamma_up = gamma_down = gamma_total/2` for closed-shell RHF).

### Attractive `U`

The two-body integrals are factorized exactly via an eigendecomposition of
the interaction, allowing negative eigenvalues (attractive `U`) with a
signed auxiliary metric — not just the positive-semi-definite (repulsive)
case. **The catch is convergence, not the factorization itself**: for the
4x4, `U=-2, t=1` lattice used in `examples/`, a systematic scan across
fillings with the actual DIIS+warm-up solver found that ph-RPA/GW only
converges in narrow windows of `nelec`: `[9.8, 10.05]` right around
`nelec=10`, and roughly `[1.5, 2]` near-empty. Half filling (`nelec=16`)
and most fillings in between or beyond — `4, 6, 8, 9.5, 9.7, 10.1, 10.2,
10.3, 10.5, 10.7, 10.8, 12, 14` — all run to `MAXITER` oscillating without
ever converging. (An earlier scan with plain linear mixing, and a naive
DIIS variant with no warm-up, found an even narrower window,
`[9.95,10.05]`; DIIS+warm-up genuinely reaches a few more fillings that
weaker mixing schemes could not — it is a real improvement, not just a
faster path to the same failures — but the underlying instability itself
doesn't move.) This is a genuine ph-RPA pairing/CDW-type instability, not
a bug — particle-hole RPA is not the right method for attractive
interactions once you're close enough to one of these instabilities, and
exactly how close is "too close" is apparently quite lattice/filling-
specific rather than simply "away from half filling."

## Examples

`examples/` contains ready-to-run scripts for the same 4x4 (16-site) PBC
lattice (`t=1, t'=0`), each writing its own saved `*_output.txt` next to
the generated FCIDUMP:

| Runner script | FCIDUMP used | `U` | `nelec` | `--init` | Purpose | Iters | scGW energy |
|---|---|---|---|---|---|---|---|
| `run_4x4_hubbard.py` | writes `FCIDUMP` | 2 | — | — | Generates the repulsive lattice's Hamiltonian file | — | — |
| `run_4x4_hubbard_attractive.py` | writes `FCIDUMP_attractive` | −2 | — | — | Generates the attractive lattice's Hamiltonian file | — | — |
| `run_scgw_hubbard_4x4.py` | `FCIDUMP` | 2 | 10 | hf | Baseline repulsive scGW run | 9 | −21.67110373 |
| `run_scgw_hubbard_4x4_attractive.py` | `FCIDUMP_attractive` | −2 | 10 | hf | Baseline attractive scGW run (exercises the signed-RI path) | 11 | −28.68703449 |
| `run_scgw_hubbard_4x4_core_init.py` | `FCIDUMP` | 2 | 10 | **core** | `--init` consistency check — same answer as the baseline from a different starting basis | 9 | −21.67110373 |
| `run_scgw_hubbard_4x4_fractional_nelec.py` | `FCIDUMP` | 2 | **10.5** | hf | Fractional `--nelec` on the repulsive lattice | 13 | −21.42639936 |
| `run_scgw_hubbard_4x4_fractional_nelec_attractive.py` | `FCIDUMP_attractive` | −2 | **9.95** | hf | Fractional `--nelec` on the attractive lattice (`10.5`, the repulsive example's value, does *not* converge here — `9.95` was picked to sit inside one of the narrow converging windows described above) | 16 | −28.54551498 |

```bash
cd examples
python3 run_4x4_hubbard.py              # writes FCIDUMP
python3 run_scgw_hubbard_4x4.py         # runs scGW, saves *_output.txt
```

## Conventions

Both scripts share the same physics conventions (imaginary-time Green's
function sign, IR/sparse-sampling setup, Dyson equation solved for
`dG = G - G_HF`, Galitskii-Migdal total energy) — see the module
docstring at the top of `scgw_dg_v1.py` for the full set of formulas, and
`scgw_hubbard.py`'s docstring for how the lattice case maps onto it.
