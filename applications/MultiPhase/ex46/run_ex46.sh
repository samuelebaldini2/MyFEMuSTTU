#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# USER CONFIGURATION
# ============================================================
# ------------------------------------------------------------
# MPI
# ------------------------------------------------------------

NPROC=8
NPRINT=100
NREINIT=100

# ------------------------------------------------------------
# Problem
# ------------------------------------------------------------

DIM=2
SIMULATION="rb2"
SYMMETRIC=1
AXISYMMETRIC=0

# ------------------------------------------------------------
# Grid configurations
# ------------------------------------------------------------

UNIFORM_LEVELS=(2 3 4 5)
ADAPTIVE_LEVELS=(4)
LEVEL_OFFSET_PSI=0
LEVEL_OFFSET=2

# Combined mean-free pressure certificate + permanent fine-Psi cleanup.
# Retained all-cut components keep the first patch's mean-free stabilization.
UNSUPPORTED_PRESSURE_TREATMENT="${UNSUPPORTED_PRESSURE_TREATMENT:-cleanup}" # cleanup | mean-free | reclassify | off
UNSUPPORTED_PRESSURE_GAMMA="${UNSUPPORTED_PRESSURE_GAMMA:-0.01}"
PHASE_CLEANUP_SUPPORT_MIN="${PHASE_CLEANUP_SUPPORT_MIN:-1e-8}"
PHASE_CLEANUP_MAX_VOLUME="${PHASE_CLEANUP_MAX_VOLUME:-0}"
PHASE_CLEANUP_MAX_CELL_FRACTION="${PHASE_CLEANUP_MAX_CELL_FRACTION:-0.25}"
PHASE_CLEANUP_MAX_TOTAL_FRACTION="${PHASE_CLEANUP_MAX_TOTAL_FRACTION:-0}"
CUT_DETECTION="${CUT_DETECTION:-precise}"

# ------------------------------------------------------------
# Level-set reinitialization
# ------------------------------------------------------------

REINIT_METHOD="closest-point"
CLOSEST_POINT_MARKER_DENSITY=2

# ------------------------------------------------------------
# Time discretization
# ------------------------------------------------------------

NSTEPS=(3000)

# ------------------------------------------------------------
# Cutfem integration
# ------------------------------------------------------------

CUTFEM_INTEGRATION="quadratic"     # linear | quadratic
SURFACE_MOMENT_ORDER=5
SURFACE_WEIGHTS="${SURFACE_WEIGHTS:-3}" # 1: legacy scalar weight; 3: component RHS weights

# ------------------------------------------------------------
# Velocity multigrid
# ------------------------------------------------------------

MULTIGRID_TYPE="mg"

# ------------------------------------------------------------
# Executable / options
# ------------------------------------------------------------

EXECUTABLE="./MultiPhase_ex46"
OPTIONS_FILE="./input/FS_solver.options"

# ------------------------------------------------------------
# PETSc configuration
# ------------------------------------------------------------

KSP_MONITOR=false
KSP_VIEW=false
OPTIONS_LEFT=true


# ============================================================
# Full-precision checkpoints and restart
# ============================================================

CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-}" # empty: print interval; 0: disable
RESTART_FROM="${RESTART_FROM:-}"       # completed step directory with manifest.chk
STOP_AFTER_STEP="${STOP_AFTER_STEP:-}" # absolute step; keep original NSTEPS


# ============================================================
# Basic checks
# ============================================================

if [[ -z "${CHECKPOINT_DIR}" ]]; then
  echo "ERROR: CHECKPOINT_DIR must not be empty."
  exit 1
fi
for value in "${CHECKPOINT_EVERY}" "${STOP_AFTER_STEP}"; do
  if [[ -n "${value}" && ! "${value}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: CHECKPOINT_EVERY and STOP_AFTER_STEP must be nonnegative integers when set."
    exit 1
  fi
done

case "${UNSUPPORTED_PRESSURE_TREATMENT}" in
  cleanup|mean-free|reclassify|off) ;;
  *) echo "ERROR: UNSUPPORTED_PRESSURE_TREATMENT must be cleanup, mean-free, reclassify or off."; exit 1 ;;
esac

if [[ "${SURFACE_WEIGHTS}" != "1" && "${SURFACE_WEIGHTS}" != "3" ]]; then
  echo "ERROR: SURFACE_WEIGHTS must be 1 or 3."
  exit 1
fi

if [[ "${MULTIGRID_TYPE}" != "hmg" &&
      "${MULTIGRID_TYPE}" != "mg" ]]; then
  echo "ERROR: MULTIGRID_TYPE must be 'hmg' or 'mg'."
  exit 1
fi

if (( NPROC < 1 )); then
  echo "ERROR: NPROC must be >= 1."
  exit 1
fi

if (( LEVEL_OFFSET < 0 )); then
  echo "ERROR: LEVEL_OFFSET must be >= 0."
  exit 1
fi

if (( SYMMETRIC == 1 && AXISYMMETRIC == 1 )); then
  echo "ERROR: SYMMETRIC and AXISYMMETRIC cannot both be 1."
  exit 1
fi

if [[ "${CUTFEM_INTEGRATION}" != "linear" &&
      "${CUTFEM_INTEGRATION}" != "quadratic" ]]; then
  echo "ERROR: CUTFEM_INTEGRATION must be linear or quadratic."
  exit 1
fi


# ============================================================
# Generate FS_solver.options
# ============================================================

generate_options_file() {

  local uniform_levels="$1"
  local adaptive_levels="$2"
  local level_offset="$3"

  local nlevels

  nlevels=$((uniform_levels + adaptive_levels - level_offset))

  if (( nlevels < 1 )); then

    echo "ERROR: Number of solver levels must be >= 1." >&2
    echo "       N = uniform_levels + adaptive_levels - level_offset" >&2
    echo "       N = ${uniform_levels} + ${adaptive_levels} - ${level_offset}" >&2

    return 1
  fi

  mkdir -p "$(dirname "${OPTIONS_FILE}")"

  : > "${OPTIONS_FILE}"


  # ==========================================================
  # Level 0
  # ==========================================================

  cat >> "${OPTIONS_FILE}" <<EOF_OPTIONS
# ============================================================
# Level 0
# ============================================================

# Velocity multigrid type:
#   hmg -> AMG
#   mg  -> GMG

-ksp_type fgmres
-ksp_rtol 1.e-8
-ksp_atol 1.e-10
-ksp_divtol 1.e+50
-ksp_max_it 200

-level-0ksp_max_it 200

-level-0ksp_norm_type unpreconditioned
# -level-0ksp_monitor

-level-0fieldsplit_0_pc_type ${MULTIGRID_TYPE}
-level-0fieldsplit_0_sub_ksp_type preonly
-level-0fieldsplit_0_sub_pc_type lu
-level-0fieldsplit_0_sub_factor_mat_solver_type mumps


-level-0fieldsplit_1_pc_type ${MULTIGRID_TYPE}
-level-0fieldsplit_1_sub_ksp_type preonly
-level-0fieldsplit_1_sub_pc_type lu
-level-0fieldsplit_1_sub_factor_mat_solver_type mumps

EOF_OPTIONS


  # ==========================================================
  # Outer multigrid levels >= 1
  # ==========================================================

  for ((i=1; i<nlevels; ++i)); do

    cat >> "${OPTIONS_FILE}" <<EOF_OPTIONS
# ============================================================
# Level ${i}
# ============================================================

# ------------------------------------------------------------
# FieldSplit level solver
# ------------------------------------------------------------

-level-${i}ksp_norm_type unpreconditioned
# -level-${i}ksp_view_final_residual
# -level-${i}ksp_monitor

-level-${i}ksp_type gmres
-level-${i}ksp_rtol 1.e-8
-level-${i}ksp_atol 1.e-10
-level-${i}ksp_divtol 1.e+50
-level-${i}ksp_max_it 200

-level-${i}pc_fieldsplit_schur_fact_type upper
-level-${i}pc_fieldsplit_schur_precondition selfp

# ------------------------------------------------------------
# Velocity
# ------------------------------------------------------------

-level-${i}fieldsplit_0_ksp_type preonly
-level-${i}fieldsplit_0_pc_type ${MULTIGRID_TYPE}
-level-${i}fieldsplit_0_mg_levels_ksp_type chebyshev
-level-${i}fieldsplit_0_mg_levels_ksp_max_it 2
-level-${i}fieldsplit_0_mg_levels_pc_type jacobi

# ------------------------------------------------------------
# Pressure
# ------------------------------------------------------------

-level-${i}fieldsplit_1_ksp_type preonly
-level-${i}fieldsplit_1_pc_type ${MULTIGRID_TYPE}
-level-${i}fieldsplit_1_mg_levels_ksp_type chebyshev
-level-${i}fieldsplit_1_mg_levels_ksp_max_it 2
-level-${i}fieldsplit_1_mg_levels_pc_type jacobi

EOF_OPTIONS

  done

  printf '%s\n' "${nlevels}"
}


# ============================================================
# PETSc command-line options
# ============================================================

PETSC_OPTIONS=()

if [[ "${KSP_MONITOR}" == true ]]; then
  PETSC_OPTIONS+=(
    -ksp_monitor_true_residual
  )
fi

if [[ "${KSP_VIEW}" == true ]]; then
  PETSC_OPTIONS+=(
    -ksp_view
  )
fi

if [[ "${OPTIONS_LEFT}" == true ]]; then
  PETSC_OPTIONS+=(
    -options_left
  )
fi

if (( NPROC > 1 )); then
  PETSC_OPTIONS+=(
    -matptap_via hypre
  )
fi


# ============================================================
# Number of runs
# ============================================================

TOTAL_RUNS=$(( \
  ${#UNIFORM_LEVELS[@]} * \
  ${#ADAPTIVE_LEVELS[@]} * \
  ${#NSTEPS[@]} \
))

RUN_INDEX=0

if [[ -n "${RESTART_FROM}" && "${TOTAL_RUNS}" != "1" ]]; then
  echo "ERROR: RESTART_FROM requires one entry in UNIFORM_LEVELS, ADAPTIVE_LEVELS and NSTEPS."
  echo "Keep the original grid and NSTEPS values; select the one saved configuration."
  exit 1
fi

RESTART_ARGUMENTS=(--checkpoint-dir "${CHECKPOINT_DIR}")
if [[ -n "${CHECKPOINT_EVERY}" ]]; then
  RESTART_ARGUMENTS+=(--checkpoint-every "${CHECKPOINT_EVERY}")
fi
if [[ -n "${RESTART_FROM}" ]]; then
  RESTART_ARGUMENTS+=(--restart "${RESTART_FROM}")
fi
if [[ -n "${STOP_AFTER_STEP}" ]]; then
  RESTART_ARGUMENTS+=(--stop-after-step "${STOP_AFTER_STEP}")
fi


# ============================================================
# Run all requested configurations
# ============================================================

for uniform_levels in "${UNIFORM_LEVELS[@]}"; do

  for adaptive_levels in "${ADAPTIVE_LEVELS[@]}"; do

    # --------------------------------------------------------
    # Generate PETSc options for this grid
    # --------------------------------------------------------

    NLEVELS=$(
      generate_options_file \
        "${uniform_levels}" \
        "${adaptive_levels}" \
        "${LEVEL_OFFSET}"
    )


    # --------------------------------------------------------
    # Run all requested time resolutions on this grid
    # --------------------------------------------------------

    for nsteps in "${NSTEPS[@]}"; do

      RUN_INDEX=$((RUN_INDEX + 1))

      echo
      echo "============================================================"
      echo "ex46 run ${RUN_INDEX}/${TOTAL_RUNS}"
      echo "============================================================"
      echo "MPI ranks          : ${NPROC}"
      echo "Uniform levels     : ${uniform_levels}"
      echo "Adaptive levels    : ${adaptive_levels}"
      echo "Level offset       : ${LEVEL_OFFSET}"
      echo "Level offset psi   : ${LEVEL_OFFSET_PSI}"
      echo "CutFEM integration : ${CUTFEM_INTEGRATION}"
      echo "Surface RHS weights: ${SURFACE_WEIGHTS}"
      echo "Solver levels      : ${NLEVELS}"
      echo "Number of steps    : ${nsteps}"
      echo "Dimension          : ${DIM}"
      echo "Simulation         : ${SIMULATION}"
      echo "Velocity MG        : ${MULTIGRID_TYPE}"
      echo "Options file       : ${OPTIONS_FILE}"
      echo "Reinit method      : ${REINIT_METHOD}"
      echo "Pressure treatment : ${UNSUPPORTED_PRESSURE_TREATMENT}"
      echo "Mean-free gamma    : ${UNSUPPORTED_PRESSURE_GAMMA}"
      echo "Cleanup support min: ${PHASE_CLEANUP_SUPPORT_MIN} (combined certificate)"
      echo "Psi AMR correction    : ${PSI_AMR_CORRECTION:-on}"
      echo "Checkpoint root    : ${CHECKPOINT_DIR}"
      echo "Checkpoint interval: ${CHECKPOINT_EVERY:-print interval}"
      echo "Restart source     : ${RESTART_FROM:-fresh run}"
      echo "Stop after step    : ${STOP_AFTER_STEP:-original end}"
      echo "============================================================"
      echo

      mpirun -n "${NPROC}" \
        "${EXECUTABLE}" \
        "${PETSC_OPTIONS[@]}" \
        -options_file "${OPTIONS_FILE}" \
        --uniform-levels "${uniform_levels}" \
        --adaptive-levels "${adaptive_levels}" \
        --level-offset "${LEVEL_OFFSET}" \
        --level-offset-psi "${LEVEL_OFFSET_PSI}" \
        --unsupported-pressure-treatment "${UNSUPPORTED_PRESSURE_TREATMENT}" \
        --unsupported-pressure-gamma "${UNSUPPORTED_PRESSURE_GAMMA}" \
        --phase-cleanup-support-min "${PHASE_CLEANUP_SUPPORT_MIN}" \
        --phase-cleanup-max-volume "${PHASE_CLEANUP_MAX_VOLUME}" \
        --phase-cleanup-max-cell-fraction "${PHASE_CLEANUP_MAX_CELL_FRACTION}" \
        --phase-cleanup-max-total-fraction "${PHASE_CLEANUP_MAX_TOTAL_FRACTION}" \
        --cutfem-integration "${CUTFEM_INTEGRATION}" \
        --surface-moment-order "${SURFACE_MOMENT_ORDER}" \
        --surface-weights "${SURFACE_WEIGHTS}" \
        --nsteps "${nsteps}" \
        --dim "${DIM}" \
        --simulation "${SIMULATION}" \
        --symmetric "${SYMMETRIC}" \
        --axisymmetric "${AXISYMMETRIC}" \
        --nprint "${NPRINT}" \
        --nreinit "${NREINIT}" \
        --reinit-method "${REINIT_METHOD}" \
        --closest-point-marker-density "${CLOSEST_POINT_MARKER_DENSITY:-1}" \
        --psi-amr-correction "${PSI_AMR_CORRECTION:-on}" \
        --cut-detection "${CUT_DETECTION}" \
        "${RESTART_ARGUMENTS[@]}"

      echo

    done
  done
done
