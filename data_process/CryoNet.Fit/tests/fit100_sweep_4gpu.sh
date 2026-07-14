#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${CRYONET_FIT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
RUN_ID="${1:-$(date +%Y%m%d_%H%M%S)}"
RESULTS_ROOT="${SWEEP_RESULTS_ROOT:-/data1/jobs/test_cryonet.fit}"
BASE_DIR="${SWEEP_BASE_DIR:-${RESULTS_ROOT}/${RUN_ID}}"
PARTITION="${SWEEP_PARTITION:-gpu}"
GPUS="${SWEEP_GRES_GPUS:-4}"
CPUS="${SWEEP_CPUS:-80}"
JOB_NAME="${SWEEP_JOB_NAME:-fit100_4gpu}"

mkdir -p "${BASE_DIR}"

echo "run_id=${RUN_ID}"
echo "results_root=${RESULTS_ROOT}"
echo "base_dir=${BASE_DIR}"
echo "partition=${PARTITION}"
echo "gpus=${GPUS}"
echo "cpus=${CPUS}"

srun -p "${PARTITION}" --gres="gpu:${GPUS}" -c "${CPUS}" --job-name="${JOB_NAME}" \
    bash -lc 'cd "$1"; source ../env_312; conda activate cryofold; export SWEEP_BASE_DIR="$2"; bash "$1/tests/fit100_sweep_4gpu_inner.sh"' \
    _ "${ROOT}" "${BASE_DIR}"

bash "${ROOT}/tests/fit100_collect_results.sh" "${BASE_DIR}"
