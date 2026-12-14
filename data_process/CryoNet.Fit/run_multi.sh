#!/bin/bash

set -euo pipefail

usage() {
    cat <<'EOF' >&2
Usage: ./run_multi.sh <map_path> <pdb_input> [-o out_dir] [-r resolution] [-s search_resolution] [--ang-interval degrees] [-n topn] [-t den_thr] [-v voxel_size] [-b batch_size] [-w batch_workers] [-j fit_workers] [-g gpu_id] [--refine-top-k N] [--no-local-refine] [--force]

Arguments:
  map_path   Target map file (.mrc/.map/.ccp4)
  pdb_input  One of:
             1) a single PDB/CIF file
             2) a directory containing PDB/CIF files
             3) a .txt/.list file with one PDB/CIF path per line

Options:
  -o out_dir     Output directory. Default: <map_dir>/fit_multi
  -r resolution  Fit resolution. Default: 4.5
  -s resolution  Global search resolution. Default: fit resolution
  --ang-interval degrees
                 Global Euler angle search interval. Default: runner default
  -n topn        Keep top-N candidates per input. Default: 1
  -t den_thr     Override density threshold
  -v voxel_size  Internal search voxel size in Angstrom. Default: 2.0
  -b batch_size  GPU batched search size. Default: 64
  -w workers     GPU batched worker threads. Default: 1
  -j fit_workers Concurrent structure fits on one GPU. Default: auto
  -g gpu_id      Use one specific physical GPU via CUDA_VISIBLE_DEVICES
  --no-local-refine       Disable local rigid-body refinement
  --local-refine-iters N  Local refinement max iterations. Default: 20
  --local-refine-rot D    Local refinement rotation bound in degrees. Default: 8.0
  --local-refine-shift A  Local refinement shift bound in Angstrom. Default: 16.0
  --local-refine-resolution R  Local refinement scoring resolution. Default: fit resolution
  --refine-top-k N        Coarse-fit all inputs, then local-refine only top-N by coarse corr
  --force        Recompute outputs even if target files already exist

Scoring uses the built-in vector-product V method.
EOF
}

case "${1:-}" in
    -h|--help)
        usage
        exit 0
        ;;
esac

if [[ $# -lt 2 ]]; then
    usage
    exit 1
fi

map_path="$1"
pdb_input="$2"
shift 2

script_path="${BASH_SOURCE[0]}"
if resolved_path=$(readlink -f "$script_path" 2>/dev/null); then
    script_path="$resolved_path"
fi
script_dir="$(cd "$(dirname "$script_path")" && pwd)"
runner_path="${script_dir}/runner.py"

resolution="4.5"
search_resolution=""
ang_interval=""
topn="1"
den_thr=""
voxel_size="2.0"
out_dir=""
batch_size="64"
batch_workers="1"
fit_workers=""
skip_existing="1"
gpu_id=""
local_refine="1"
local_refine_iters=""
local_refine_rot=""
local_refine_shift=""
local_refine_resolution=""
refine_top_k=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -o|--out-dir)
            out_dir="$2"
            shift 2
            ;;
        -r|--resolution)
            resolution="$2"
            shift 2
            ;;
        -s|--search-resolution)
            search_resolution="$2"
            shift 2
            ;;
        --ang-interval)
            ang_interval="$2"
            shift 2
            ;;
        -n|--topn)
            topn="$2"
            shift 2
            ;;
        -t|--den-thr)
            den_thr="$2"
            shift 2
            ;;
        -v|--voxel-size)
            voxel_size="$2"
            shift 2
            ;;
        -b|--batch-size)
            batch_size="$2"
            shift 2
            ;;
        -w|--workers)
            batch_workers="$2"
            shift 2
            ;;
        -j|--fit-workers)
            fit_workers="$2"
            shift 2
            ;;
        -g|--gpu-id)
            gpu_id="$2"
            shift 2
            ;;
        --no-local-refine)
            local_refine="0"
            shift
            ;;
        --local-refine-iters)
            local_refine_iters="$2"
            shift 2
            ;;
        --local-refine-rot)
            local_refine_rot="$2"
            shift 2
            ;;
        --local-refine-shift)
            local_refine_shift="$2"
            shift 2
            ;;
        --local-refine-resolution)
            local_refine_resolution="$2"
            shift 2
            ;;
        --refine-top-k)
            refine_top_k="$2"
            shift 2
            ;;
        --force)
            skip_existing="0"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage
            exit 1
            ;;
    esac
done

if [[ -z "$out_dir" ]]; then
    out_dir="$(dirname "$map_path")/fit_multi"
fi

if [[ ! -f "$runner_path" ]]; then
    echo "CryoNet.fit runner not found: $runner_path" >&2
    exit 1
fi

cmd=(
    python "$runner_path"
    multi
    "$map_path"
    "$pdb_input"
    "$out_dir"
    --resolution "$resolution"
    --topn "$topn"
    --voxel-size "$voxel_size"
    --batch-size "$batch_size"
    --batch-workers "$batch_workers"
)

if [[ -n "$search_resolution" ]]; then
    cmd+=(--search-resolution "$search_resolution")
fi

if [[ -n "$ang_interval" ]]; then
    cmd+=(--ang-interval "$ang_interval")
fi

if [[ "$local_refine" == "0" ]]; then
    cmd+=(--no-local-refine)
fi

if [[ -n "$local_refine_iters" ]]; then
    cmd+=(--local-refine-maxiter "$local_refine_iters")
fi

if [[ -n "$local_refine_rot" ]]; then
    cmd+=(--local-refine-rot "$local_refine_rot")
fi

if [[ -n "$local_refine_shift" ]]; then
    cmd+=(--local-refine-shift "$local_refine_shift")
fi

if [[ -n "$local_refine_resolution" ]]; then
    cmd+=(--local-refine-resolution "$local_refine_resolution")
fi

if [[ -n "$refine_top_k" ]]; then
    cmd+=(--refine-top-k "$refine_top_k")
fi

if [[ -n "$den_thr" ]]; then
    cmd+=(--den-thr "$den_thr")
fi

if [[ -n "$fit_workers" ]]; then
    export CRYONET_FIT_FIT_WORKERS="$fit_workers"
fi

if [[ "$skip_existing" == "0" ]]; then
    cmd+=(--force)
fi

if [[ -n "$gpu_id" ]]; then
    echo "Using physical GPU: $gpu_id"
    CUDA_VISIBLE_DEVICES="$gpu_id" "${cmd[@]}"
else
    "${cmd[@]}"
fi
