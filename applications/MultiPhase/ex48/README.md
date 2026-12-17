# ex48 — conservative Q2 rising bubble, tests 1 and 2

This is a 2D experiment based on MultiPhase/ex46 at `63cdf9a`. It keeps
the Taylor–Hood velocity and two pressure fields, pressure ghost penalties,
flow field split, and semi-Lagrangian RK4 predictor. The experiment asks how
closely a continuous Q2 interface can follow an independently conserved
cell fraction at every step.

## Full RB1 and RB2 comparison

From the repository root, using an existing FEMuS build directory, run

```sh
cmake -S . -B build -DBUILD_MULTI_PHASE=ON
cmake --build build --target MultiPhase_ex48 ex48_mass_test -j 4
cd build/applications/MultiPhase/ex48
./ex48_mass_test
./run_benchmarks.sh
```

The launcher runs RB1 and RB2 with correction off and with the guarded
local method. It writes one
log and CSV per run and calls `python3 compare_bubbles.py` after all four
finish. Its default is one MPI rank and no VTK snapshots. To use multiple
MPI ranks and save snapshots at 30-step intervals, set `NPROC` and
`PRINT_EVERY` in the environment. The mass step remains on rank zero.

For a single run use, for example,

```sh
./run_ex48.sh --benchmark rb2 --mass guarded --print-every 0
```

For a separate control that uses only a global scalar shift, run
`INCLUDE_GLOBAL=1 ./run_benchmarks.sh`. This adds two histories named
`rb1_mass_global.csv` and `rb2_mass_global.csv`. The control projects
the accepted area onto the same conservative target without trying
to fit each cell. It uses the sum of the nine cut derivatives to
initialize the scalar solve. The original `on` path still applies the
local reconstruction and then closes any remaining global defect.
The optional `guarded` mode attempts the same six local updates. It
keeps the result only when both the cell and area tolerances are met.
Otherwise it discards all local updates and applies the scalar shift
to the original predictor. This distinguishes global conservation from
local convergence. The original `on` path can accept large intermediate
updates even when the global defect is small.

Use `./run_benchmarks.sh guarded global` to run both controls against
the uncorrected cases. The script always includes `off`. To compare saved histories without
running FEMuS again, use `python3 compare_bubbles.py --modes guarded global`
or supply any combination of the three correction modes. The comparison
requires a complete history for each selected case and mode.

**Reproducing the original local method.** Use `--mass on` with
`run_ex48.sh` to investigate it separately. In the 64 × 64 RB1 test
with one MPI rank, the original method advanced through step 109.
The corresponding RB2 run advanced through step 293. RK4 departure
points left the domain on the following steps in both runs.
The launcher defaults to `guarded` for the full suite.
Supplying `on` explicitly to `run_benchmarks.sh` reproduces the original
experiment and can interrupt the suite. A direct run without a mass
option still uses the original method for backward compatibility.

The benchmark preset fixes 300 steps over [0,3], Δt = 0.01. It uses
the full 1 × 2 domain with an 8 × 8 base mesh and five uniform
refinements. Velocity and pressure use 64 × 64 cells on level 3. The
Q2 interface and conservative cell fractions use 256 × 256 cells on
level 5, an offset of two. These are counts of elements. Each velocity
component has 129 × 129 nodes and the level set has 513 × 513 nodes.
The cells have different horizontal and vertical sizes. Face fluxes use
the appropriate normal spacing, the pressure-like projection for the
color flux uses the inverse squared spacings, and area uses hx times hy.
All cases use closest-point reinitialization every 30 steps.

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

The four `rb1_mass_{off,guarded}.csv` and `rb2_mass_{off,guarded}.csv` histories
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
up to CSV output. `seconds` measures color transport, correction and
publication of the fields. Both modes transport the fractions independently
on their own evolving interfaces. The correction-off case still measures
its local discrepancies. A small global defect does not imply small
local errors. Inspect the closure and local tolerance counts together.

## Measured results on the uniform hierarchy

Each complete run used one MPI rank, Δt = 0.01 and reinitialization
every 30 steps. The following measurements come from the benchmark
code at `e28b28f`. The peak drift is the largest absolute Q2 area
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

## Original small RB1 smoke test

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
| `--mass` | on | Use `off` for advection alone, `global` for scalar closure, `guarded` for local reconstruction with rollback, or `on` for the original method. All modes transport the conservative fractions |

The full RB1 box is [0,1] × [0,2]. The initial radius is 0.25, the center
is (0.5, 0.5), and the area is π/16. The shared RB1 configuration supplies
densities 100 and 1000, viscosities 1 and 10, surface tension 24.5 and
vertical gravity −0.98. The sides allow slip and the ends are no-slip.
In the original smoke test, the three uniform meshes have 8 × 16, 16 × 32 and 32 × 64 QUAD9 cells.
Flow is solved through level 1 and the interface lives on level 2.

## One step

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

## Reconstruction and integration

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
A failed global closure raises an error. For `global`, `closure_steps` counts the scalar trials and `iterations` is always zero.

## Reading the results

`mass_on.csv` and `mass_off.csv` include the initial state and every step.
VTK output goes to `output_on` and `output_off`. Each new run replaces its
CSV. The velocity is the staggered velocity used for that transport step.

| Columns | Interpretation |
| --- | --- |
| `area_initial`, `area_cons`, `area_predictor`, `area_final` | Initial Q2 area, conservative target, transported area and accepted Q2 area |
| `area_drift` | Signed final Q2 area minus the initial Q2 area |
| `l1_before`, `l1_after` | Sum of absolute cell fraction errors weighted by cell area |
| `max_before`, `max_after` | Largest absolute cell fraction error, including inactive cells |
| `local_converged` | Local tolerance reached with correction enabled, or the initial state |
| `iterations`, `backtracks`, `closure_steps`, `shift`, `max_q` | Accepted Newton updates, rejected trials, scalar trials, scalar shift and maximum nodal change |
| `local_rollback` | One if guarded mode discarded its local result. Iterations and backtracks still count the work spent on it. The shift and nodal change describe the accepted field |
| `substeps`, `seconds` | Color substeps and elapsed mass-step time including field publication |
| `planar_area`, `center_y`, `mean_v`, `circularity` | Existing planar diagnostics from ex46, with a different area approximation |

Use `area_drift` for mass conservation and `max_after` to check local
agreement. The planar diagnostic can differ from π/16 even at step zero.

## Scope

The fixed Cartesian hierarchy avoids remapping the conserved fractions.
The mass algorithm gathers owned DOFs on rank zero and broadcasts accepted
fields. This is intended for two-dimensional experiments. Dynamic AMR, 3D,
distributed reconstruction and restart of the additional field remain
outside this prototype. `FlowAssembly.hpp` is an application-local copy
of the ex46 assembly so changes to ex46 need separate review here.

The standalone test covers the circle, a hidden positive strip, all nine
Jacobian entries in both integration directions, stationary and moving
fluxes, subcycling, local reconstruction, the disabled path, a uniform scalar shift and an
incompatible target that exercises global closure.

## Original small-grid validation run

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
