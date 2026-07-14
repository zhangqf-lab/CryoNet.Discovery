#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${CRYONET_FIT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
MAP_PATH="${SWEEP_MAP_PATH:-/data1/jobs/test_cryonet.fit/48116_B.map}"
BASE_DIR="${SWEEP_BASE_DIR:?SWEEP_BASE_DIR is required}"
RESOLUTION="${SWEEP_RESOLUTION:-3.1}"
VOXEL_SIZE="${SWEEP_VOXEL_SIZE:-2.0}"
BATCH_SIZE="${SWEEP_BATCH_SIZE:-128}"
REFINE_TOP_K="${SWEEP_REFINE_TOP_K:-10}"
GPU_LIST="${SWEEP_GPUS:-0 1 2 3}"

THRESHOLDS=(none 0)
WORKERS=(10 20 30)
ITERS=(10 20 30)
read -r -a GPUS <<< "${GPU_LIST}"

mkdir -p "${BASE_DIR}/logs" "${BASE_DIR}/outs" "${BASE_DIR}/queue"

QUEUE="${BASE_DIR}/queue/pending.tsv"
LOCK="${BASE_DIR}/queue/pending.lock"

cd "${ROOT}"
PDBS="$(awk '/^pdbs=/{sub(/^pdbs=/, ""); print; exit}' run_multi_100.sh)"
if [[ -z "${PDBS}" ]]; then
    echo "Failed to read pdbs= from run_multi_100.sh" >&2
    exit 1
fi

: > "${QUEUE}"
for thr in "${THRESHOLDS[@]}"; do
    for workers in "${WORKERS[@]}"; do
        for iters in "${ITERS[@]}"; do
            label="mV_t${thr}_w${workers}_i${iters}"
            summary="${BASE_DIR}/outs/${label}/summary.tsv"
            if [[ -s "${summary}" ]]; then
                continue
            fi
            printf "%s\t%s\t%s\t%s\n" "${label}" "${thr}" "${workers}" "${iters}" >> "${QUEUE}"
        done
    done
done

next_item() {
    local item
    exec 9>"${LOCK}"
    flock 9
    item="$(head -n 1 "${QUEUE}" || true)"
    if [[ -n "${item}" ]]; then
        tail -n +2 "${QUEUE}" > "${QUEUE}.tmp"
        mv "${QUEUE}.tmp" "${QUEUE}"
    fi
    flock -u 9
    exec 9>&-
    printf "%s" "${item}"
}

run_one() {
    local gpu_id="$1"
    local label="$2"
    local thr="$3"
    local workers="$4"
    local iters="$5"
    local out_dir="${BASE_DIR}/outs/${label}"
    local log_path="${BASE_DIR}/logs/${label}.log"
    local start_epoch end_epoch elapsed rc

    mkdir -p "${out_dir}"
    start_epoch="$(date +%s)"

    local cmd=(
        ./run_multi.sh
        "${MAP_PATH}"
        "${PDBS}"
        -o "${out_dir}"
        -r "${RESOLUTION}"
        -v "${VOXEL_SIZE}"
        -n 1
        -b "${BATCH_SIZE}"
        -w "${workers}"
        -g "${gpu_id}"
        --local-refine-iters "${iters}"
        --refine-top-k "${REFINE_TOP_K}"
        --force
    )
    if [[ "${thr}" == "0" ]]; then
        cmd+=(-t 0)
    fi

    {
        echo "label=${label}"
        echo "mode=V den_thr=${thr} workers=${workers} local_refine_iters=${iters} gpu=${gpu_id}"
        echo "out_dir=${out_dir}"
        printf 'command:'
        printf ' %q' "${cmd[@]}"
        printf '\n'
        echo "started_at=$(date -Is)"
    } > "${log_path}"

    set +e
    "${cmd[@]}" >> "${log_path}" 2>&1
    rc=$?
    set -e

    end_epoch="$(date +%s)"
    elapsed=$((end_epoch - start_epoch))
    echo "finished_at=$(date -Is)" >> "${log_path}"
    echo "exit_code=${rc}" >> "${log_path}"
    echo "elapsed_sec=${elapsed}" >> "${log_path}"
}

worker_loop() {
    local gpu_id="$1"
    local item label thr workers iters
    while true; do
        item="$(next_item)"
        if [[ -z "${item}" ]]; then
            break
        fi
        IFS=$'\t' read -r label thr workers iters <<< "${item}"
        run_one "${gpu_id}" "${label}" "${thr}" "${workers}" "${iters}"
    done
}

for gpu_id in "${GPUS[@]}"; do
    worker_loop "${gpu_id}" &
done
wait
