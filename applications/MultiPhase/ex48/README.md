# ex48 — conservative Q2 rising bubble, test 1

This is a 2D experiment based on MultiPhase/ex46 at `63cdf9a`. It keeps
the Taylor–Hood velocity and two pressure fields, pressure ghost penalties,
flow field split, and semi-Lagrangian RK4 predictor. The experiment asks how
closely a continuous Q2 interface can follow an independently conserved
cell fraction at every step.

## Build and run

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
| `--mass` | on | With `off`, continue tracking the conservative fraction and leave the transported interface unchanged |

The full RB1 box is [0,1] × [0,2]. The initial radius is 0.25, the center
is (0.5, 0.5), and the area is π/16. The shared RB1 configuration supplies
densities 100 and 1000, viscosities 1 and 10, surface tension 24.5 and
vertical gravity −0.98. The sides allow slip and the ends are no-slip.
The three uniform meshes have 8 × 16, 16 × 32 and 32 × 64 QUAD9 cells.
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

In FEMuS the RB1 bubble is the **positive** phase. With predictor ψ* and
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
| `substeps`, `seconds` | Color substeps and elapsed mass-step time including MPI transfers |
| `planar_area`, `center_y`, `mean_v`, `circularity` | Existing planar diagnostics from ex46, with a different area approximation |

Use `area_drift` for mass conservation and `max_after` to check local
agreement. The planar diagnostic can differ from π/16 even at step zero.

## Scope

The fixed Cartesian hierarchy avoids remapping the conserved fractions.
The mass algorithm gathers owned DOFs on rank zero and broadcasts accepted
fields. This is intended for small RB1 experiments. Dynamic AMR, 3D,
distributed reconstruction and restart of the additional field remain
outside this prototype. `FlowAssembly.hpp` is an application-local copy
of the ex46 assembly so changes to ex46 need separate review here.

The standalone test covers the circle, a hidden positive strip, all nine
Jacobian entries in both integration directions, stationary and moving
fluxes, subcycling, local reconstruction, the disabled path and an
incompatible target that exercises global closure.

## Short validation run

With one MPI rank, Δt = 0.001 and reinitialization every 30 steps,
the first 100 steps reached t = 0.1. The peak absolute Q2 area drift
was 3.04e−13 with correction and 1.45e−6 without it. The largest
corrected cell fraction residual was 7.12e−9. There were 95 steps with
one Newton update, four with two and one with three. No scalar shift
was needed. A separate two-rank run completed six steps with
reinitialization every three steps.

These are short checks of the coupling and mass accounting. Accuracy
and convergence over the full rise to t = 3 remain to be tested.
The test build used GCC 14 and PETSc 3.22 with local compiler aliases
for the older GMRES refinement API in the parent library. No PETSc
compatibility changes are part of ex48.
