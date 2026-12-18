# ex48 — conservative Q2 rising bubble, tests 1 and 2

This is a 2D experiment based on MultiPhase/ex46 at `63cdf9a`. It keeps
the Taylor–Hood velocity and two pressure fields, pressure ghost penalties,
flow field split, and semi-Lagrangian RK4 predictor. The default corrects the area of a closed bubble
directly from its Q2 level set. No conservative color field is transported
in either the default path or the uncorrected baseline.

## Full RB1 and RB2 comparison

From the repository root, using an existing FEMuS build directory, run

```sh
cmake -S . -B build -DBUILD_MULTI_PHASE=ON
cmake --build build --target MultiPhase_ex48 ex48_mass_test -j 4
cd build/applications/MultiPhase/ex48
./ex48_mass_test
./run_benchmarks.sh
```

The launcher runs `off` and `global` for both cases and writes one log and
CSV per run. It calls `python3 compare_bubbles.py` after all four finish.
The default is one MPI rank and no VTK snapshots. To use multiple MPI ranks
and save snapshots, set `NPROC` and `PRINT_EVERY` in the environment. The
correction runs on rank zero. For a single case use, for example,

```sh
./run_ex48.sh --benchmark rb2 --mass global --print-every 0
```

The previous cell-based experiments remain opt-in. Only `--mass on` and
`--mass guarded` allocate and transport `Ccons`. The latter discards
unconverged local fits before applying a scalar shift. Use
`./run_benchmarks.sh global guarded` to include both alongside `off`.
The original `on` method became unstable at steps 110 and 294 for RB1
and RB2, respectively. Test it separately. The comparison script needs a
complete history for each selected case and mode.

The benchmark preset fixes 300 steps over [0,3], Δt = 0.01. It uses
the full 1 × 2 domain with an 8 × 8 base mesh and five uniform
refinements. Velocity and pressure use 64 × 64 cells on level 3. The
Q2 interface uses 256 × 256 cells on level 5, an offset of two. These are counts of elements. Each velocity
component has 129 × 129 nodes and the level set has 513 × 513 nodes.
The cells have different horizontal and vertical sizes. The area
weight is hx times hy. All cases use closest-point reinitialization every 30 steps.

| Case | Bubble density | Outer density | Bubble viscosity | Outer viscosity | Surface tension |
| --- | ---: | ---: | ---: | ---: | ---: |
| RB1 | 100 | 1000 | 1 | 10 | 24.5 |
| RB2 | 1 | 1000 | 0.1 | 10 | 1.96 |

The two presets use the same initial circle, gravity and boundary
conditions. The benchmark uses direct Q2 interpolation on the Cartesian
mesh for the frozen-velocity RK4 stages. For the shape diagnostics the
precise Q2 phase mask selects cells for the ex46 planar fit. Full cells
are integrated with tensor Simpson weights. The original ex46 diagnostics
use a sampled sign test that can miss small cuts. Planar area, perimeter,
circularity and the phase averages are therefore sensitive to the cut
selection. They are distinct from the area obtained by integrating the
positive Q2 region. Small overshoots of planar circularity above one
can occur.

The four default `rb1_mass_{off,global}.csv` and `rb2_mass_{off,global}.csv` histories
contain 301 rows each. Re-running a configuration replaces its files.
The comparison script checks for missing steps and nonfinite values,
then produces three tables.

- `rb_summary.csv` contains terminal values, extrema with their times,
  tolerance counts, Newton and fallback counts, and elapsed times.
  The two velocity windows split at t = 1.5. A window maximum can be
  an endpoint, so it need not be a distinct local peak.
- `rb_timeseries.csv` combines all samples and adds signed relative
  area drift, bubble mass per unit depth, and the difference between
  the accepted area and the conservative target.
- `rb_differences.csv` gives the final signed difference (corrected minus off),
  maximum absolute difference with its time, and RMS difference over
  steps 1 through 300 for each numeric diagnostic.

`time` is the accepted interface time. The velocity is frozen at the
midpoint of the step, recorded in `velocity_time`. The last velocity is
sampled at 2.995 on the final geometry at 3. No extra velocity solve is
performed. The initial velocity is zero. `step_seconds` includes the
flow solve, reinitialization when scheduled, transport and diagnostics
up to CSV output. `seconds` measures the area calculation, correction and
field publication. It includes color transport only when a local method
was selected. Weighted runs record separate velocity-cell balances. Combined tables leave unavailable values empty and differences
are computed only for metrics present in both histories.

## Weighted correction with space–time phase fluxes

Run the standard RB pair and both controls with

```sh
PROFILE_EVERY=30 AUDIT_WEIGHTED=1 ./run_benchmarks.sh global weighted
```

The two optional variables default to zero. A single case can be run with
`./run_ex48.sh --benchmark rb2 --mass weighted --profile-every 30 --audit-weighted 1 --print-every 0`.
Use the usual `--reinit-every 30` schedule for the comparison script.
The standalone mass test also exercises a face first covered halfway
through a step, a hidden crossing, a full phase, reversible translation,
opposite-signed errors, scalar closure, and a stationary step after reinitialization.

### What changes in a step

The new mode uses one phase-area target per **velocity** element. On the
benchmark grid this sums the positive areas of 4 × 4 fine Q2 elements.
The starting color is the last accepted area divided by the patch area.
The implementation works in physical area units throughout. It remeasures
the accepted geometry after each operation, so a failed local match is
never carried forward as an independent color field.

1. Solve the original flow problem. On scheduled reinitialization steps,
   measure the area change against the accepted geometry at the same time.
   Correct immediately, before RK4. This stage uses no velocity or flux.
2. Advect the level set with the original velocity. On each coarse
   interior face, compute one transfer and add it to the two neighbors
   with opposite signs. The boundary flux is zero. The normal velocity
   used for this transfer receives a constant offset per coarse face.
   The graph Poisson projection in `FaceFluxes.hpp` balances full-face
   means on the velocity grid. It leaves the flow and characteristics
   unchanged. The factorization is reused.
3. For each fine edge on a coarse face, `SpaceTimeFlux.hpp` uses the two
   end traces and a half-step backward characteristic trace to build a
   Q2 polynomial in normalized edge position s and time. Integrate the
   quadratic normal velocity a + bs + cs² over the positive region of
   this polynomial, scaled by the edge length and time step. This needs
   only H00, H10 and H20. It is an adaptation of the moving face coverage
   idea of [Roenby et al.](https://doi.org/10.1098/rsos.160405).
4. Set e to the expected patch area minus the actual predictor area.
   The expected area is the previous area minus net outward transport
   for advection, or simply the previous area for reinitialization.
   Define S as the positive patch integral of delta(Psi), including the
   inverse gradient from the coarea formula.
5. At each fine node, add sum(w e) / (sum(w S) + epsilon) to Psi, with
   unit gain. The weights are tensor products of centered cubic B-splines
   supported within two velocity elements per direction. Epsilon is 5%
   of the mean positive patch sensitivity. With no interface support,
   use zero increment. Positive e expands the bubble. This smoothing
   avoids dividing by the sensitivity of an individual tiny cut.
6. Close the remaining global error with the existing constant shift to
   the initial Q2 area. Only the scalar shift is iterated. Remeasure the
   final patch areas and use them as the starting geometry next time.

The local targets are estimates. Time interpolation and the difference
between projected flux velocities and unprojected characteristics can
produce errors. The transport is conservative in the sum but does not
guarantee bounded patch fractions. The code measures excess area beyond
either bound without clipping it. The global solve ensures the total area
constraint. Smoothing leaves a measurable local residual.

### Weighted diagnostics

- `*_mass_weighted.csv` follows the global schema. The predictor,
  shift, maximum change and closure count refer to advection. The mass
  timer includes both stages, optional audit work and publication.
- `*_balance_weighted.csv` has 300 advection and 10 reinitialization
  records for a full benchmark. Reinitialization at step n is at
  (n−1) dt. Area columns track the starting state, transported target,
  raw geometry, spatially adjusted geometry and final accepted geometry.
  L1 means sum of absolute area residuals over patches. Max denotes the
  largest absolute patch residual. Outside capacity sums the area of
  target undershoots and overshoots.
- `--audit-weighted 1` adds a scalar-only comparison from the exact same
  raw geometry at each stage. It also recomputes advection with two
  half-length time slabs using additional quarter-step traces. The L1
  change in targets measures sensitivity to time interpolation. Neither
  check changes the state. Audit work increases the reported cost.
- `--profile-every N` saves `*_profiles_MODE.csv` every N steps including
  step zero. Each row gives the cell indices and the nine fine nodal Psi
  values with x varying fastest. Cells with a strict sign certificate are
  omitted. Weighted runs also export `*_patches_weighted.csv` with velocity
  element indices and nontrivial target, raw and accepted area triples.
- `compare_bubbles.py --modes global weighted` verifies the two balance
  stages and generates `rb_balance_summary.csv` and
  `rb_weighted_vs_global.csv` alongside the usual three tables.

## Scalar correction for a closed bubble

Store the initial area A0 using a sharp Q2 cut integral. After each RK4
prediction, find one scalar q such that the positive area of ψ* − q
equals A0 to an absolute tolerance of 1e−12. The initial slope is
−∫δ(ψ*) dx. `AreaCorrection.hpp` computes the area and slope together
using only the constant volume and delta moments, H00 and δ00, on
each cut cell. The delta weight already includes the inverse gradient.
Subsequent safeguarded secant or bisection trials request H00 alone.
There is no face projection, fraction update or local Newton solve.
`off` measures the predictor with H00 alone and leaves it unchanged.

The mask `C` is still derived from the accepted level set for the flow
assembly. It is not transported. The target A0 assumes a closed domain,
constant phase density, no phase change and no net injection. Open
boundaries or sources would require an appropriate area budget.
One total area constraint cannot preserve separate bubbles independently.

## Earlier measurements with transported color

Each complete run used one MPI rank, Δt = 0.01 and reinitialization
every 30 steps. The following measurements come from the benchmark
code at `e28b28f`, before removing color from `global` and `off`. The peak drift is the largest absolute Q2 area
change from step zero. The other three columns use planar diagnostics.

| Case | Correction | Peak area drift | Final vertical center | Peak rise speed | Minimum circularity |
| --- | --- | ---: | ---: | ---: | ---: |
| RB1 | off | 8.56708e-6 | 1.0808739 | 0.2407286 | 0.8999712 |
| RB1 | guarded | 7.96557e-13 | 1.0808691 | 0.2407268 | 0.8999592 |
| RB1 | global | 7.96557e-13 | 1.0808691 | 0.2407268 | 0.8999592 |
| RB2 | off | 1.36108e-4 | 1.1255597 | 0.2490405 | 0.4882500 |
| RB2 | guarded | 9.48019e-13 | 1.1256743 | 0.2490392 | 0.4882189 |
| RB2 | global | 9.47992e-13 | 1.1256744 | 0.2490393 | 0.4882190 |

The guarded method kept only the first local update in RB1 and the
first two in RB2. It discarded the local fit and applied a scalar shift
on the remaining 299 and 298 steps. The largest accepted cell fraction
errors reached 0.318 and 0.991 respectively. A scalar shift alone gave
essentially the same area control at lower cost. The results show that
the local reconstruction still needs work at this resolution and time
step. These paired tests do not establish trajectory accuracy.

For the original `on` runs, the last accepted circularities were 0.221
at t = 1.09 in RB1 and 0.228 at t = 2.93 in RB2. The corresponding
uncorrected values were 0.959 and 0.496. The original RB2 log also
reported four cut quadrature tolerance warnings. Neither incomplete
history is used in the full-interval table.

## Small RB1 smoke test

Use an existing FEMuS build configured with `BUILD_MULTI_PHASE=ON`.
From the repository root, with the build directory named `build`, run

```sh
cmake -S . -B build -DBUILD_MULTI_PHASE=ON
cmake --build build --target MultiPhase_ex48 ex48_mass_test -j 4
cd build/applications/MultiPhase/ex48
./ex48_mass_test
NPROC=2 ./run_ex48.sh --stop-after-step 100
NPROC=2 ./run_ex48.sh --mass off --stop-after-step 100
python3 check_rb1.py
```

The optional Python check compares the first 100 default steps.
The launcher supplies the PETSc options for the two flow levels. It defaults
to one MPI rank and one OpenMP thread per rank. Run `./run_ex48.sh` for the
full interval. Use separate working directories for concurrent jobs with
the same correction setting.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--nsteps` | 3000 | Sets the step size to 3 divided by this number |
| `--stop-after-step` | 0 | Stop early while keeping the original step size, or use 0 for the full run |
| `--print-every` | 30 | VTK interval in steps, or 0 to disable |
| `--reinit-every` | 30 | Closest-point reinitialization interval in steps, or 0 to disable |
| `--mass` | global | `off` for advection alone, `global` for area control, `weighted` for patch correction plus global closure, `guarded` or `on` for the legacy local methods |

The full RB1 box is [0,1] × [0,2]. The initial radius is 0.25, the center
is (0.5, 0.5), and the area is π/16. The shared RB1 configuration supplies
densities 100 and 1000, viscosities 1 and 10, surface tension 24.5 and
vertical gravity −0.98. The sides allow slip and the ends are no-slip.
In the original smoke test, the three uniform meshes have 8 × 16, 16 × 32 and 32 × 64 QUAD9 cells.
Flow is solved through level 1 and the interface lives on level 2.

## Optional cell-based methods

1. Solve the ex46 momentum and continuity equations using the previous
   corrected geometry. The first velocity solve takes a half step. Later
   solves use Crank–Nicolson. Prolong the midpoint velocity to the fine grid.
   Temporary pressure reclassification affects only the flow mask `C`.
2. Run any scheduled closest-point reinitialization and backtrack the Q2
   level set with the same midpoint velocity. The old accepted interface
   remains available for the color flux.
3. Advance the persistent DG0 field `Ccons`, initialized once by Q2 cuts.
   A graph Poisson solve projects interior face means to zero cell
   divergence. This compensates for the weakly divergence-free Taylor–Hood
   velocity without changing it in the flow solve. Boundary flux is zero.
   On each internal face, integrate the corrected quadratic normal velocity
   over the positive intervals of the old and predicted Q2 traces and
   average those fluxes. Limit the difference from a CFL-subcycled upwind
   step using the mass and capacity of both neighbors. Apply every transfer
   once with opposite signs. The bounds hold up to floating-point roundoff.
4. Reconstruct the interface with the cell targets from `Ccons`. Publish
   the corrected fine-grid `Psi`, invalidate cached geometry and rebuild
   the flow classification `C` and its coarse restriction. Keep `Ccons`
   independent even when local reconstruction does not converge.

### Local reconstruction and integration

In FEMuS the rising bubble is the **positive** phase. With predictor ψ* and
correction q, a cell residual is the fraction of ψ* − q > 0 minus `Ccons`.
Its derivative in direction Nᵢ is the negative integral of Nᵢ/|∇ψ| along
the cut divided by the cell area. On the affine unit-square map this is
the negative plain delta moment. The delta weight already includes the
inverse gradient. The normalization of the level-set polynomial is undone
when contracting the moments.

`Q2Cut.hpp` requests one positive volume moment and the nine delta
monomials xⁱyʲ with i,j ≤ 2 in a single masked planar integration.
The backend uses degree-four indexing. The mask selects only this tensor
subset, which is transformed to all nine nodal derivatives. Residual-only
trials request the constant volume only. The flow surface rule is separate
and uses degree six. A sufficient Q2 sign bound skips work far from the
interface. Ambiguous cells use precise detection, including interior roots.

`Reconstruction.hpp` uses the row-sum lumped Q2 mass matrix W with β = 0.
At each iterate q, solve for a minimum-change **total** correction p
subject to Jp = Jq − r. The row-normalized Schur matrix for J W⁻¹ Jᵀ
has a 1e−12 diagonal regularization. Backtrack along p − q until the
sum of squared cell residuals decreases. Recompute the cuts after every
trial and rebuild the Jacobian on the next iteration. All adjacent cells
share the same Q2 degrees of freedom.

The local target is a maximum fraction error of 1e−8 with an absolute
area error of at most 1e−12. There are at most six Newton iterations.
A pure cell with no interface derivative still contributes to the errors.
If the local solve stalls or exhausts its budget with an outstanding area
defect, a safeguarded scalar shift attempts to close that defect. The CSV
reports this separately and remeasures the local errors after the shift.
A failed global closure raises an error.

## Reading the results

`mass_global.csv` and `mass_off.csv` include the initial state and every step.
VTK output goes to `output_global` and `output_off`. Each new run replaces its
CSV. The velocity is the staggered velocity used for that transport step.

| Columns | Interpretation |
| --- | --- |
| `area_initial`, `area_target`, `area_predictor`, `area_final` | Initial Q2 area, target, transported area and accepted Q2 area |
| `area_cons` | Total transported DG0 fraction area, local methods only |
| `area_drift` | Signed final Q2 area minus the initial Q2 area |
| `l1_before`, `l1_after` | Sum of absolute cell fraction errors weighted by cell area |
| `max_before`, `max_after` | Largest absolute cell fraction error, including inactive cells |
| `local_converged` | Local tolerance reached with correction enabled, or the initial state |
| `iterations`, `backtracks`, `closure_steps`, `shift`, `max_q` | Accepted Newton updates, rejected trials, scalar trials, scalar shift and maximum nodal change |
| `local_rollback` | One if guarded mode discarded its local result. Iterations and backtracks still count the work spent on it. The shift and nodal change describe the accepted field |
| `substeps`, `seconds` | Color substeps and elapsed mass-step time including field publication |
| `planar_area`, `center_y`, `mean_v`, `circularity` | Existing planar diagnostics from ex46, with a different area approximation |

Use `area_drift` for mass conservation. Local errors, color bounds,
substeps, local iterations, backtracks and rollback flags appear only
for `guarded` and `on`. The CSV reader also accepts histories from the
earlier benchmark, using `area_cons` as the target when needed. The
planar diagnostic can differ from π/16 even at step zero.

## Scope

The default path requires only the initial area on the fixed hierarchy.
The mass algorithm gathers owned DOFs on rank zero and broadcasts accepted
fields. This is intended for two-dimensional experiments. Dynamic AMR, 3D,
distributed reconstruction and checkpoint restart remain
outside this prototype. `FlowAssembly.hpp` is an application-local copy
of the ex46 assembly so changes to ex46 need separate review here.

The standalone test covers the circle, a hidden positive strip, all nine
Jacobian entries in both integration directions, stationary and moving
fluxes, subcycling, local reconstruction, the disabled path, a uniform scalar shift and an
incompatible target that exercises global closure.

## Original small-grid validation run with local reconstruction

With one MPI rank, Δt = 0.001 and reinitialization every 30 steps,
the first 100 steps reached t = 0.1. The peak absolute Q2 area drift
was 3.04e−13 with correction and 1.45e−6 without it. The largest
corrected cell fraction residual was 7.12e−9. There were 95 steps with
one Newton update, four with two and one with three. No scalar shift
was needed. A separate two-rank run completed six steps with
reinitialization every three steps.

These are short checks of the coupling and mass accounting. For the full
rise use the benchmark preset above. A single resolution cannot
establish convergence under refinement.
The test build used GCC 14 and PETSc 3.22 with local compiler aliases
for the older GMRES refinement API in the parent library. No PETSc
compatibility changes are part of ex48.
