#!/usr/bin/env bash
# Run from the build directory. Each case uses the same time and mesh settings.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
# Explicit modes can be selected independently of the original local method.
modes=("${@:-global}")
if (( $# == 0 )) && [[ "${INCLUDE_GLOBAL:-0}" == 1 ]]; then modes+=(guarded); fi
for mode in "${modes[@]}"; do
  case "$mode" in
    on|guarded|global|weighted) ;;
    *) echo "Use ./run_benchmarks.sh [on] [guarded] [global] [weighted]" >&2; exit 1 ;;
  esac
done
for case_name in rb1 rb2; do
  for mode in off "${modes[@]}"; do
    label="${case_name}_mass_${mode}"
    printf 'Running %s on %s MPI rank(s)\n' "$label" "${NPROC:-1}"
    ./run_ex48.sh --benchmark "$case_name" --mass "$mode" \
      --reinit-every 30 --print-every "${PRINT_EVERY:-0}" \
      --profile-every "${PROFILE_EVERY:-0}" --audit-weighted "${AUDIT_WEIGHTED:-0}" > "$label.log" 2>&1 || {
        tail -n 25 "$label.log" >&2
        exit 1
      }
    tail -n 1 "$label.csv"
  done
done
python3 compare_bubbles.py --modes "${modes[@]}"
