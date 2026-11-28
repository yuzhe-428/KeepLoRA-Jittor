#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
case "${1:-}" in
  train|test) action="$1" ;;
  *) echo "Usage: bash experiments/multilayer/run_full_jittor.sh train|test [float64|float32]" >&2; exit 2 ;;
esac
precision="${2:-float64}"
case "$precision" in
  float64)
    destination=results/multilayer_full/jittor_fp64
    export KEEP_BLAS_THREADS="${KEEP_BLAS_THREADS:-4}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-3}"
    export DISABLE_MULTIPROCESSING="${DISABLE_MULTIPROCESSING:-1}"
    ;;
  float32) destination=results/multilayer_full/jittor ;;
  *) echo "Precision must be float64 or float32" >&2; exit 2 ;;
esac
verify=()
if [[ "$action" == test && "$precision" == float64 ]]; then
  verify=(--verify-first-task)
fi
exec bash run_cpu.sh experiments/multilayer/jittor_run.py "$action" \
  --first 0 --rank 16 --stable-tail --precision "$precision" \
  --inputs data/multilayer_full/inputs.npz --out "$destination" "${verify[@]}"
