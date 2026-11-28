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
| `rhfb.py` | Restricted Hartree-Fock-Bogoliubov (RHFB) for a lattice Hamiltonian read from an FCIDUMP-like file — pairing/BCS-type mean field, for regimes (e.g. attractive `U`) where scGW's particle-hole RPA is not the right method. Shares its FCIDUMP reader, RHF/core guess, signed-RI factorization and DIIS mixing with `scgw_hubbard.py`. |
| `scgwb_hubbard.py` | Finite-temperature scGW in the Nambu/Gorkov (Bogoliubov) formalism — same IR/sparse-sampling machinery as `scgw_hubbard.py`, generalized to the `2n x 2n` Nambu space so it can represent pairing (`Panom`), starting from a BCS-ansatz guess. `--sign-xob` controls the sign of the anomalous polarizability/self-energy terms; the default (`-1`, the physically-derived `chi0`) is RPA-unstable for a paired reference, so `+1` is needed for e.g. the attractive Hubbard dimer (see `examples/run_scgwb_hubbard_dimer_attractive_U9.py` and the module docstring). `scgwb_hubbard_fortran_grids.py` is a separate, T=0 real-frequency-contour version translated bit-for-bit from a validated Fortran reference. |
| `scgf2_hubbard.py` | Finite-temperature, fully self-consistent GF2 (second-order Green's function perturbation theory) for a lattice Hamiltonian — `scgw_hubbard.py` with the RPA/GW screening step replaced by the bare-ERI GF2 self-energy diagram, ported from QuAcK's Fortran `scGF2_AO_itau_iw.f90`/`Sigma_c_GF2B_he_prime`. No bosonic propagator at all (unlike scGW's `Wc`) — only the fermionic IR basis is needed. |
| `bccsd_hubbard.py`, `bccsd_lambda.py`, `scan_bccsd_quack.py` | Bogoliubov CCSD (BCCSD) for the Hubbard model, numpy only. Works in the ph-transformed HFB quasi-particle basis (`t1` = 2-QP, `t2` = 4-QP amplitudes; Signoracci/Duguet formulation). HFB reference from QuAcK's RHFB (`hfb_bin`); `<N>` fixed through `Delta_mu` with `--convention number` (H - mu N, default) or `jt` (QP-spectrum shift, reproduces the Data_Scripts_JT/HFB_CCSD data). `bccsd_lambda.py` holds the Lambda amplitudes and the 1-/2-RDM, obtained with a small reverse-mode autodiff over the CCSD residual (checked against finite differences in `tests/`). `scan_bccsd_quack.py` runs a U-scan (QuAcK HFB + BCCSD, one CSV row per U). `tests/`: CCSD vs Fock-space CCSD, Hubbard dimer, Lambda/RDM vs finite differences, exact-diagonalisation reference. |
| `examples/` | Ready-to-run 4x4 Hubbard lattice examples (repulsive and attractive `U`), including saved output. |
| `scan/` | `U`-scan driver scripts for `scgw_hubbard.py`/`scgwb_hubbard.py`/`scgf2_hubbard.py` (cold-start each point, retry from the last converged point on failure, stop the scan otherwise) — see "Scans" below. |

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
- `--init {hf,core,cdw}`: how to build the fixed single-particle basis
  the scGW loop runs in. `hf` (default) converges RHF from PySCF's own
  default starting guess; `core` just diagonalizes the bare one-body
  (hopping) Hamiltonian, skipping RHF entirely; `cdw` converges RHF from
  an explicit staggered starting density (all electrons on the
  odd-numbered sites, none on the even ones), needed for the attractive
  Hubbard model once `|U|>2t` per site at half filling, where the
  uniform density is only a saddle point and the default guess gets
  stuck there instead of sliding downhill to the true, lower CDW
  minimum (see `examples/run_scgw_hubbard_dimer_attractive_U9.py`). The
  self-consistency loop rebuilds the full mean field and self-energy
  from scratch regardless of `--init`, so all three converge to the
  *same* final scGW energy and density matrix **provided the guess
  landed in the right basin to begin with** — `core` is a consistency
  check (see `examples/run_scgw_hubbard_4x4_core_init.py`), or useful
  when RHF itself is hard to converge (e.g. a degenerate half-filled
  shell).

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

## 4. Lattice RHFB (`rhfb.py`)

Restricted Hartree-Fock-Bogoliubov: a pairing (BCS-type) mean field, for
regimes where scGW's particle-hole RPA above is not the right tool (see
the attractive-`U` note just above — that's exactly the physics RHFB is
built to handle instead). Built following the algorithm and conventions
of Mauricio's `RHFB.f90` (QuAcK, `src/HF/RHFB.f90`), with two deliberate
differences:

- **`mu`-finding**: `scipy.brentq` on a fixed bracket built from the
  guess orbital energies (`eps.min()-2, eps.max()+2`) — the same pattern
  `scgw_hubbard.py` uses — rather than `RHFB.f90`'s hand-rolled bisection
  + finite-difference-Newton scheme.
- **Initial guess**: not thermal (Fermi-Dirac) smearing. Instead, the
  analytic BCS ansatz for an assumed constant gap `Delta_guess =
  eps.max()-eps.min()` (the guess orbitals' full bandwidth): every
  orbital gets a genuinely fractional occupation and a sizeable pairing-
  amplitude seed (checked numerically: `Delta_guess ~ |U|` leaves the
  band-edge orbitals essentially un-fractional — tying it to the
  bandwidth instead is what actually works, and scales correctly
  regardless of `U`'s size relative to `t`).

Mixing *does* match `RHFB.f90`: DIIS with the same commutator error,
`err = H_HFB.R_old - R_old.H_HFB` (not a naive raw-vs-mixed difference,
which turned out to matter — see below), with a short plain-mixing
warm-up and a trust-region fallback (reject a DIIS step that moves
further than plain mixing would) layered on top for extra robustness.

```bash
python3 rhfb.py [FCIDUMP_FILE] [--nelec N] [--init hf|core|uniform]
```

Same `FCIDUMP_FILE`/`--nelec` semantics as `scgw_hubbard.py` (fractional/
odd `nelec` supported the same way). No `--beta`: this is a `T=0` HFB
loop — at each iteration, the `n` negative-energy quasiparticle states of
the `2n x 2n` Bogoliubov matrix are filled exactly, not Fermi-smeared.
`--init` has a third option here beyond `hf`/`core`: `uniform` skips
diagonalization for the guess entirely and distributes `nelec`
homogeneously over every site instead (same `P_ii`, same nonzero
`Panom_ii` everywhere — a zero guess `Panom` would immediately hit the
same `Delta=0` step-function problem described below) — a manifestly
translationally-symmetric starting point, for fillings where the `hf`/
`core` guess is itself already an arbitrary symmetry-broken choice.
**Verified it does not, by itself, fix `nelec=16`** (below): a symmetric
start doesn't prevent the *dynamics* from later breaking symmetry once
real pairing develops (still 200 iterations, still oscillating between
`-16.06` and `-19.10`) — the degeneracy lives in the lattice's own
Hamiltonian at that filling, not in the guess, so it isn't a "fix" for
that case, though it works correctly (and matches `hf`/`core` exactly)
everywhere else tested.

**Verified behavior** (see `examples/` below): for repulsive `U`, and for
attractive `U` too weak to overcome the single-particle gap at a given
filling, pairing relaxes to exactly zero and RHFB reproduces the plain
RHF energy to full precision (`Delta=0` is the trivial special case of
HFB, so this is the right sanity check). Where pairing genuinely appears
— half filling with attractive `U` (massive Fermi-level degeneracy),
attractive `U` strong enough to overcome a filling's single-particle
gap, or a fractional filling near `nelec=10` for attractive `U` (see
below) — RHFB converges to an energy *below* RHF's (as it must,
variationally) with a real gap opening in the quasiparticle spectrum
where the normal state had none.

**Fractional `nelec`, attractive `U`**: converges cleanly and quickly
(genuine `dConv -> ~1e-10`), including at `nelec=9.9` and `10.1` —
exactly the fillings where `scgw_hubbard.py`'s ph-RPA genuinely fails to
converge for this same lattice (see its README section above). RHFB is
the right mean-field tool for precisely that regime.

**Fractional `nelec`, repulsive `U` (or attractive `U` wanting zero
pairing)**: converges to the right energy quickly, but a fractional
target can force `mu` to sit exactly on a degenerate crossing while
`Delta` genuinely wants to relax to `0` — once it does, the off-diagonal
part of `Panom` becomes a true zero mode (zero feedback into `P`,
`Delta`, `mu`, or the energy at all: for an on-site interaction, `Delta`
only ever depends on `Panom`'s *diagonal*), so it drifts under residual
numerical noise forever and the run never prints `"Converged."` even
though the energy has long since settled to the right answer. This is a
genuinely marginal/degenerate corner case, not a bug — not something
this repo's examples exercise, since it isn't representative of normal
use.

**Integer `nelec=16` (exact half filling), repulsive `U`**: does *not*
converge either, and unlike the fractional-filling case above, this is
not (only) a harmless zero mode: `dConv` reaches machine precision
(`~1e-15`) while the total energy keeps swinging by a factor of 5-7x in
`EL(pairing)` right through iteration 200, with `||Panom||`'s *norm*
frozen but its actual pattern still changing. That combination means the
solver keeps hopping between multiple distinct, each-individually-self-
consistent pairing solutions rather than settling on one — expected,
given the massive 6-fold Fermi-level degeneracy at this exact filling
already makes even plain RHF spontaneously break translational symmetry
into an arbitrary CDW-like pattern for this lattice (see `scgw_hubbard.py`
usage earlier in this project). A `uniform` starting guess (see `--init`
above) does not fix this on its own — the degeneracy is in the
Hamiltonian at this filling, not in the guess, so a symmetric start still
lets the dynamics spontaneously break it once real pairing develops. Not
resolved yet; flagged here rather than silently accepted.

## 5. Lattice scGWB (`scgwb_hubbard.py`)

Finite-temperature scGW in the Nambu/Gorkov (Bogoliubov) formalism: the
same IR/sparse-sampling machinery as `scgw_hubbard.py`, generalized to
the `2n x 2n` Nambu space so it can represent pairing (`Panom`), starting
from a BCS-ansatz guess instead of plain RHF. A separate file,
`scgwb_hubbard_fortran_grids.py`, keeps a T=0 real-frequency-contour
version translated bit-for-bit from a validated Fortran reference
unchanged.

**How it differs from `scgw_hubbard.py`:**

| | `scgw_hubbard.py` (scGW) | `scgwb_hubbard.py` (scGWB) |
|---|---|---|
| Formalism | Normal-state GW | Nambu/Gorkov (Bogoliubov) GW |
| Working space | `n x n` (site basis) | `2n x 2n` (he/hh/ee/eh blocks) |
| Can represent pairing? | No (`Panom` doesn't exist) | Yes (`Panom`, anomalous density) |
| Reference | RHF (`hf`/`core`/`cdw` guess) | BCS-ansatz RHFB |
| Interaction | Signed RI (`ri_from_eri`) | Signed RI (same routine) |
| `mu` treatment | Re-solved every iteration via `brentq` (`mu` shifts `eps` uniformly — cheap) | Re-solved every iteration via `brentq`, but through a Woodbury solve in the fixed quasiparticle eigenbasis (`mu` couples via `-mu*Sz`, which doesn't commute with a paired reference) |
| Chi0/Sigma_c | Standard particle-hole bubble/self-energy | Same formulas plus anomalous (`hh`/`ee`) cross-terms, weighted by `sign_xob` |
| `sign_xob` | N/A | Controls the anomalous-channel sign; default `-1` (the physically-derived `chi0`), but `+1` is needed for RPA stability on a paired reference |
| `--restart` checkpoint | `gamma_ao` + `Sigma_c_ao` (site basis) | `P`, `Panom` + `Sigma_c` (site basis) |
| Known instability | DIIS limit-cycle at low temperature (`beta=200` on the U=-9 dimer) — confirmed non-physical, plain mixing recovers it | RPA instability for `sign_xob=-1` on a paired reference — confirmed physical (predicted by the exact Hubbard-dimer analysis), not yet fixed by better numerics here |
| Validated against | Fortran `scgw`-equivalent behavior (indirectly, via the CDW/paired duality below) | T=0 Fortran-translated `scgwb_hubbard_fortran_grids.py`, bit-for-bit |

**CDW/paired duality**: for a half-filled attractive Hubbard system with
the exact particle-hole/pseudospin SU(2) symmetry (e.g. the U=-9 dimer,
see `examples/run_scgw_hubbard_dimer_attractive_U9.py` and
`examples/run_scgwb_hubbard_dimer_attractive_U9.py`), the CDW mean-field
solution (scGW) and the paired one (scGWB) are degenerate, and with
`sign_xob=+1` that degeneracy survives at the correlated level too:
`-9.22913892` (scGW) vs. `-9.22914030` (scGWB), matching to 5 significant
figures.

**`--restart FILE`** (both scripts): if `FILE` exists, warm-starts the
self-consistency loop from it instead of cold-starting from the
RHF/BCS-ansatz guess — e.g. run at `U=-2.0` with `--restart run.npz`,
then run at `U=-2.1` with the *same* `--restart run.npz` to pick up
where the first run left off. The density is saved/restored in the site
(AO) basis, which stays fixed across a parameter scan (unlike the
RHF/BCS eigenbasis, which shifts with `U`); `Sigma_c(iw)` is saved at its
own Matsubara grid and linearly re-interpolated onto whatever grid the
new run's `beta`/`wmax` produce. Regardless of whether it existed, `FILE`
is overwritten at the end of the run with the current state, so a chain
of runs at nearby parameter values can each feed the next.

## 6. Lattice scGF2 (`scgf2_hubbard.py`)

Fully self-consistent, finite-temperature GF2 (second-order Green's
function perturbation theory): `scgw_hubbard.py` with *only* the
correlated self-energy construction replaced. GF2 has no screened
interaction at all — it uses the bare two-electron integrals directly,
following the "he" (normal, particle-hole) diagram in QuAcK's Fortran
`scGF2_AO_itau_iw.f90` and `Sigma_c_GF2B_he_prime`
(`Sigmac_AO_GF2B_itau.f90`):

```
Sigma_c(tau) = Sigma_c_GF2B_he_prime(G(tau), G(tau), G(beta-tau))
Sigma_c_GF2B_he_prime(G1,G2,G3)[a,b]
    = sum_{c,d,e,f,g,h} G1[c,d] G2[f,g] G3[h,e]
      * eri[a,e,c,f] * (2*eri[d,g,b,h] - eri[d,g,h,b])
```

Naive evaluation of this 8-index sum is `O(M^8)`; `sigma_c_he_prime()`
builds it through three rank-4 intermediates (`Ainter`/`Binter`/`Cinter`,
exactly as the Fortran subroutine does — one contraction at a time),
keeping every step at `O(M^5)`. Since GF2 has no bosonic propagator,
only the fermionic IR basis is built at all (unlike `scgw_hubbard.py`,
which also needs the bosonic basis for `Chi0`/`Wc`). All contractions
use `np.einsum(..., optimize=True)`, which dispatches to BLAS —
already multi-threaded (OpenBLAS/MKL via `OMP_NUM_THREADS`), so there's
no explicit loop left to hand-parallelize.

Same CLI, `--restart` checkpoint format, and `--etol`/DIIS machinery as
`scgw_hubbard.py` (see section 3 above) — only the self-energy differs.

```bash
python3 scgf2_hubbard.py [FCIDUMP_FILE] [--nelec N] [--beta BETA] [--init hf|core|cdw] [--etol TOL] [--restart FILE]
```

**Validation**: the Galitskii-Migdal energy at iteration 1 (cold start,
`G=G_HF` exactly) must equal `2*E_corr,MP2` for the same system — a
general identity for any correlated self-energy evaluated at the HF
reference. Checked directly against PySCF's own MP2 on a test dimer:
this caught a sign error during development (right magnitude, flipped
sign), traced to a spurious minus sign from naively substituting the
fermionic antiperiodicity `G(-tau)=-G(beta-tau)` into QuAcK's own
`G(i*tau)` storage convention (which carries an implicit factor of `i`
not present in this file's real-valued `G(tau)`). With the fix, the
method converges cleanly everywhere tested, including previously
wildly-oscillating strong-coupling cases (e.g. the attractive `U=-9`
dimer).

## Scans

`scan/scan_scgw.py`, `scan/scan_scgwb.py`, and `scan/scan_scgf2.py` each
scan `U` over the same 4x4 (16-site) lattice at `nelec=10`, `beta=100`,
`t'=0` for their respective method, writing `(U, E)` to
`scan/scGW.txt`/`scGWB.txt`/`scGF2.txt`. Default range: `U` from `-0.1`
to `-5.0` in steps of `-0.1` (edit `U_START`/`U_END`/`U_STEP` at the top
of the file to change it).

Convergence policy at each `U` point (independent per script):
1. Cold-start (no warm-start data at all).
2. If that fails to converge, retry once, warm-started (`--restart`)
   from the checkpoint of the last `U` point that *did* converge.
3. If the retry also fails, stop the scan there — the output file keeps
   every point up to (but not including) this one.

`--etol` (all three scripts) overrides the energy-convergence threshold
passed through to the underlying script's own `--etol` flag, e.g.
`python3 scan_scgw.py --etol 1e-6`.

`scan/plot.gnu` overlays `scGW.txt`/`scGWB.txt`/`scGF2.txt` (Python)
against the Fortran QuAcK references in `quack/attractive_hubbard/`.

```bash
cd scan
python3 scan_scgw.py     # or scan_scgwb.py / scan_scgf2.py
gnuplot plot.gnu
```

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
| `run_scgw_hubbard_dimer_attractive_U9.py` | `FCIDUMP_2e` | **−9** | 2 | **cdw** | 2-site dimer, `\|U\|/t=9>2`: the default `hf` guess converges to the wrong, higher-energy uniform saddle point (`E_RHF=-6.5`); `cdw` seeds RHF with a staggered starting density so it reaches the true CDW minimum (`E_RHF=-9.22222222`) instead | 10 | −9.22913892 |

`scgwb_hubbard.py` example (same dimer, Nambu/paired mean field instead of the CDW one above):

| Runner script | FCIDUMP used | `U` | `nelec` | `--sign-xob` | Purpose | Iters | scGWB energy |
|---|---|---|---|---|---|---|---|
| `run_scgwb_hubbard_dimer_attractive_U9.py` | `FCIDUMP_2e` | **−9** | 2 | **+1** | Same 2-site dimer as the scGW example above, but starting from a BCS-ansatz *paired* reference (`E_RHF=-6.5` printed is the unbiased guess used only to seed it — the RHFB energy itself, `-9.2222...`, is never printed separately, see the module docstring). `--sign-xob 1` is required: the default `-1` (the physically-derived polarizability) is RPA-unstable for a paired reference. With `+1`, the converged energy matches the scGW example above to 5 significant figures — the exact particle-hole/pseudospin SU(2) symmetry of this half-filled dimer makes the CDW (scGW) and paired (scGWB) solutions degenerate | 9 | −9.22914030 |

`rhfb.py` examples (same lattice; `RHF energy` is the guess reference RHFB is checked against):

| Runner script | FCIDUMP used | `U` | `nelec` | Purpose | Iters | RHF energy | RHFB energy |
|---|---|---|---|---|---|---|---|
| `run_rhfb_4x4.py` | `FCIDUMP` | 2 | 10 | Repulsive baseline — pairing must relax to exactly zero | 7 | −20.87500000 | −20.8750000000 |
| `run_rhfb_4x4_attractive_halffilling.py` | `FCIDUMP_attractive` | −2 | **16** | Half filling — genuine pairing from the Fermi-level degeneracy | 68 | −32.99710691 | −33.5561751327 |
| `run_4x4_hubbard_attractive_U4.py` / `run_rhfb_4x4_attractive_U4.py` | writes + runs `FCIDUMP_attractive_U4` | **−4** | 10 | Stronger `U` at a gapped filling — genuine pairing again (this same filling with `U=-2` gives zero pairing, like the repulsive baseline) | 98 | −30.25000000 | −31.2908451755 |
| `run_rhfb_4x4_attractive_fractional_nelec.py` | `FCIDUMP_attractive` | −2 | **9.9** | Fractional filling right where `scgw_hubbard.py`'s ph-RPA genuinely fails to converge (see its README section) — RHFB converges cleanly here instead | 89 | −27.12500000 | −26.8999752934 |
| (same script) | `FCIDUMP_attractive` | −2 | **10.1** | Same story, other side of half-integer-adjacent `nelec=10` | 82 | −27.12500000 | −27.2409516685 |

```bash
cd examples
python3 run_4x4_hubbard.py              # writes FCIDUMP
python3 run_scgw_hubbard_4x4.py         # runs scGW, saves *_output.txt
```

## Conventions

`scgw_dg_v1.py`, `scgw_hubbard.py`, `scgwb_hubbard.py`, and
`scgf2_hubbard.py` all share the same physics conventions (imaginary-time
Green's function sign, IR/sparse-sampling setup, Dyson equation solved
for `dG = G - G_HF`, Galitskii-Migdal total energy) — see the module
docstring at the top of `scgw_dg_v1.py` for the full set of formulas, and
`scgw_hubbard.py`'s docstring for how the lattice case maps onto it. Only
the correlated self-energy construction differs between `scgw_hubbard.py`
(RPA/GW), `scgwb_hubbard.py` (Nambu/Gorkov RPA/GW), and
`scgf2_hubbard.py` (bare-ERI GF2).
