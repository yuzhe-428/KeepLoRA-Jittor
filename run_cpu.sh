#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export nvcc_path=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${KEEP_BLAS_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export use_parallel_op_compiler=0
exec "${KEEP_PYTHON:-python3}" -u "$@"
