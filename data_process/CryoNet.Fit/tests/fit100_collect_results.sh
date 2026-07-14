#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="${1:?usage: $0 /tmp/cryonet_fit100_sweep_<run_id>}"
OUT="${BASE_DIR}/results_corrected.tsv"
TOP="${BASE_DIR}/top_results_corrected.tsv"

{
    printf "label\tmode\tden_thr\tworkers\tlocal_refine_iters\texit_code\telapsed_sec\tbest_corr\tbest_input\tbest_output\tok_count\tfailed_count\tout_dir\tlog_path\n"
    find "${BASE_DIR}/logs" -maxdepth 1 -type f -name '*.log' -print | sort | while read -r log_path; do
        label="$(basename "${log_path}" .log)"
        IFS='_' read -r mode_token thr_token workers_token iters_token <<< "${label}"
        mode="${mode_token#m}"
        den_thr="${thr_token#t}"
        workers="${workers_token#w}"
        iters="${iters_token#i}"
        out_dir="${BASE_DIR}/outs/${label}"
        summary="${out_dir}/summary.tsv"

        exit_code="$(awk -F= '/^exit_code=/{v=$2} END{print v}' "${log_path}")"
        elapsed_sec="$(awk -F= '/^elapsed_sec=/{v=$2} END{print v}' "${log_path}")"

        if [[ -s "${summary}" ]]; then
            parsed="$(awk -F'\t' '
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
            ' "${summary}")"
        else
            parsed="$(printf "\t\t\t0\t0")"
        fi

        printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
            "${label}" "${mode}" "${den_thr}" "${workers}" "${iters}" \
            "${exit_code}" "${elapsed_sec}" "${parsed}" "${out_dir}" "${log_path}"
    done
} > "${OUT}"

{
    head -n 1 "${OUT}"
    tail -n +2 "${OUT}" | sort -t $'\t' -k8,8gr -k7,7n
} > "${TOP}"

echo "${OUT}"
echo "${TOP}"

