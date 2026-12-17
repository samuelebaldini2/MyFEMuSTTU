#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
exec mpirun -n "${NPROC:-1}" ./MultiPhase_ex48 -options_file input/FS_solver.options "$@"
