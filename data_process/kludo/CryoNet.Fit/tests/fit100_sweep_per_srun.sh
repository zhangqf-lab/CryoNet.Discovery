#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${CRYONET_FIT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
MAP_PATH="${SWEEP_MAP_PATH:-/data1/jobs/test_cryonet.fit/48116_B.map}"
RUN_ID="${1:-$(date +%Y%m%d_%H%M%S)}"
RESULTS_ROOT="${SWEEP_RESULTS_ROOT:-/data1/jobs/test_cryonet.fit}"
BASE_DIR="${SWEEP_BASE_DIR:-${RESULTS_ROOT}/${RUN_ID}}"
MAX_PARALLEL="${SWEEP_MAX_PARALLEL:-4}"
CPUS_PER_JOB="${SWEEP_CPUS_PER_JOB:-24}"

THRESHOLDS=(none 0)
WORKERS=(10 20 30)
ITERS=(10 20 30)

mkdir -p "${BASE_DIR}/logs" "${BASE_DIR}/outs" "${BASE_DIR}/metrics"

RESULTS="${BASE_DIR}/results.tsv"
TOP_RESULTS="${BASE_DIR}/top_results.tsv"
TIMING="${BASE_DIR}/timing.txt"

cd "${ROOT}"
PDBS="$(awk '/^pdbs=/{sub(/^pdbs=/, ""); print; exit}' run_multi_100.sh)"
if [[ -z "${PDBS}" ]]; then
    echo "Failed to read pdbs= from run_multi_100.sh" >&2
    exit 1
fi

START_ALL="$(date +%s)"
{
    echo "run_id=${RUN_ID}"
    echo "base_dir=${BASE_DIR}"
    echo "start_epoch=${START_ALL}"
    echo "max_parallel=${MAX_PARALLEL}"
    echo "cpus_per_job=${CPUS_PER_JOB}"
    echo "map_path=${MAP_PATH}"
} > "${TIMING}"

parse_summary() {
    local summary_path="$1"
    if [[ ! -s "${summary_path}" ]]; then
        printf "\t\t\t0\t0"
        return
    fi
    awk -F'\t' '
        NR > 1 {
            gsub(/\r$/, "", $5)
            if ($5 == "ok") {
                ok += 1
                if ($3 != "" && (!seen || ($3 + 0) > best)) {
                    best = $3 + 0
                    best_input = $1
                    best_output = $2
                    seen = 1
                }
            } else if ($5 ~ /^failed:/) {
                failed += 1
            }
        }
        END {
            if (!seen) {
                best = ""
            }
            printf "%s\t%s\t%s\t%d\t%d", best, best_input, best_output, ok + 0, failed + 0
        }
    ' "${summary_path}"
}

run_one() {
    local thr="$1"
    local workers="$2"
    local iters="$3"
    local label="mV_t${thr}_w${workers}_i${iters}"
    local out_dir="${BASE_DIR}/outs/${label}"
    local log_path="${BASE_DIR}/logs/${label}.log"
    local metric_path="${BASE_DIR}/metrics/${label}.tsv"
    local start_epoch end_epoch elapsed rc parsed

    mkdir -p "${out_dir}"
    start_epoch="$(date +%s)"

    local cmd=(
        ./run_multi.sh
        "${MAP_PATH}"
        "${PDBS}"
        -o "${out_dir}"
        -r 3.1
        -v 2.0
        -n 1
        -b 128
        -w "${workers}"
        --local-refine-iters "${iters}"
        --refine-top-k 10
        --force
    )
    if [[ "${thr}" == "0" ]]; then
        cmd+=(-t 0)
    fi

    {
        echo "label=${label}"
        echo "mode=V den_thr=${thr} workers=${workers} local_refine_iters=${iters}"
        echo "out_dir=${out_dir}"
        printf 'command:'
        printf ' %q' "${cmd[@]}"
        printf '\n'
        echo "started_at=$(date -Is)"
    } > "${log_path}"

    set +e
    srun -p gpu --gres=gpu:1 -c "${CPUS_PER_JOB}" \
        --job-name="fit100_${label}" \
        bash -lc 'cd "$1"; shift; source ../env_312; conda activate cryofold; exec "$@"' \
        _ "${ROOT}" "${cmd[@]}" >> "${log_path}" 2>&1
    rc=$?
    set -e

    end_epoch="$(date +%s)"
    elapsed=$((end_epoch - start_epoch))
    echo "finished_at=$(date -Is)" >> "${log_path}"
    echo "exit_code=${rc}" >> "${log_path}"
    echo "elapsed_sec=${elapsed}" >> "${log_path}"

    parsed="$(parse_summary "${out_dir}/summary.tsv")"
    printf "%s\t%s\t%s\t%s\t%s\t%d\t%d\t%s\t%s\t%s\n" \
        "${label}" "V" "${thr}" "${workers}" "${iters}" "${rc}" "${elapsed}" \
        "${parsed}" "${out_dir}" "${log_path}" > "${metric_path}"
}

active=0
for thr in "${THRESHOLDS[@]}"; do
    for workers in "${WORKERS[@]}"; do
        for iters in "${ITERS[@]}"; do
            run_one "${thr}" "${workers}" "${iters}" &
            active=$((active + 1))
            if (( active >= MAX_PARALLEL )); then
                wait -n
                active=$((active - 1))
            fi
        done
    done
done
wait

{
    printf "label\tmode\tden_thr\tworkers\tlocal_refine_iters\texit_code\telapsed_sec\tbest_corr\tbest_input\tbest_output\tok_count\tfailed_count\tout_dir\tlog_path\n"
    find "${BASE_DIR}/metrics" -type f -name '*.tsv' -print0 | sort -z | xargs -0 cat
} > "${RESULTS}"

{
    head -n 1 "${RESULTS}"
    tail -n +2 "${RESULTS}" | sort -t $'\t' -k8,8gr -k7,7n
} > "${TOP_RESULTS}"

END_ALL="$(date +%s)"
{
    echo "end_epoch=${END_ALL}"
    echo "total_elapsed_sec=$((END_ALL - START_ALL))"
    echo "results=${RESULTS}"
    echo "top_results=${TOP_RESULTS}"
} >> "${TIMING}"

echo "Sweep complete"
echo "Results: ${RESULTS}"
echo "Top results: ${TOP_RESULTS}"
echo "Timing: ${TIMING}"
