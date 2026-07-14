#!/bin/bash

set -euo pipefail

usage() {
    cat <<'EOF' >&2
Usage: ./run_job.sh <jobid> [run_multi.sh options...]

Reads /data1/jobs/<jobid>/name.list and /data1/jobs/<jobid>/status,
then runs run_multi.sh for each <name>.mrc and <name>.pdb pair.
The resolution passed to run_multi.sh always comes from status.

Environment:
  JOBS_ROOT     Jobs root directory. Default: /data1/jobs
  PYTHON        Python executable for JSON parsing. Default: python

Job defaults:
  run_job.sh favors fitting accuracy and adds these run_multi.sh options
  unless you pass your own value: -t 0 -v 2.0 -n 1 -w 4 --local-refine-iters 20
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 1
fi

case "$1" in
    -h|--help)
        usage
        exit 0
        ;;
esac

jobid="$1"
shift

jobs_root="${JOBS_ROOT:-/data1/jobs}"
job_dir="${jobs_root}/${jobid}"
name_list="${job_dir}/name.list"
status_file="${job_dir}/status"
python_bin="${PYTHON:-python}"

script_path="${BASH_SOURCE[0]}"
if resolved_path=$(readlink -f "$script_path" 2>/dev/null); then
    script_path="$resolved_path"
fi
script_dir="$(cd "$(dirname "$script_path")" && pwd)"
run_multi_path="${script_dir}/run_multi.sh"

if [[ ! -d "$job_dir" ]]; then
    echo "Job directory not found: $job_dir" >&2
    exit 1
fi

if [[ ! -f "$name_list" ]]; then
    echo "name.list not found: $name_list" >&2
    exit 1
fi

if [[ ! -f "$status_file" ]]; then
    echo "status file not found: $status_file" >&2
    exit 1
fi

if [[ ! -x "$run_multi_path" ]]; then
    echo "run_multi.sh not found or not executable: $run_multi_path" >&2
    exit 1
fi

resolution=$(
    "$python_bin" - "$status_file" <<'PY'
import json
import sys
from pathlib import Path

status_path = Path(sys.argv[1])

try:
    data = json.loads(status_path.read_text())
except Exception as exc:
    print(f"Failed to parse JSON status {status_path}: {exc}", file=sys.stderr)
    raise SystemExit(1)


def find_resolution(value):
    if isinstance(value, dict):
        if "resolution" in value:
            return value["resolution"]
        for child in value.values():
            found = find_resolution(child)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = find_resolution(child)
            if found is not None:
                return found
    return None


resolution = find_resolution(data)
if resolution is None:
    print(f"No resolution field found in status: {status_path}", file=sys.stderr)
    raise SystemExit(1)

try:
    resolution = float(resolution)
except (TypeError, ValueError):
    print(f"Invalid resolution in status: {resolution!r}", file=sys.stderr)
    raise SystemExit(1)

if resolution <= 0:
    print(f"Invalid resolution in status: {resolution!r}", file=sys.stderr)
    raise SystemExit(1)

print(f"{resolution:g}")
PY
)

names=()
map_paths=()
pdb_paths=()

while IFS= read -r raw_name || [[ -n "$raw_name" ]]; do
    name="${raw_name//$'\r'/}"
    name="${name#"${name%%[![:space:]]*}"}"
    name="${name%"${name##*[![:space:]]}"}"

    if [[ -z "$name" || "$name" == \#* ]]; then
        continue
    fi

    case "$name" in
        *.mrc|*.map|*.ccp4|*.pdb|*.cif|*.ent)
            name="${name%.*}"
            ;;
    esac

    map_path="${job_dir}/${name}.mrc"
    pdb_path="${job_dir}/${name}.pdb"

    if [[ ! -f "$map_path" ]]; then
        echo "Map file not found for name '$name': $map_path" >&2
        exit 1
    fi

    if [[ ! -f "$pdb_path" ]]; then
        echo "PDB file not found for name '$name': $pdb_path" >&2
        exit 1
    fi

    names+=("$name")
    map_paths+=("$map_path")
    pdb_paths+=("$pdb_path")
done < "$name_list"

if [[ ${#names[@]} -eq 0 ]]; then
    echo "No names found in: $name_list" >&2
    exit 1
fi

echo "Job: $jobid"
echo "Resolution: $resolution"
echo "Total names: ${#names[@]}"

has_option() {
    local short_opt="$1"
    local long_opt="$2"
    shift 2

    for arg in "$@"; do
        if [[ "$arg" == "$short_opt" || "$arg" == "$long_opt" || "$arg" == "$long_opt="* ]]; then
            return 0
        fi
    done
    return 1
}

job_defaults=()
if ! has_option "-t" "--den-thr" "$@"; then
    job_defaults+=("-t" "0")
fi
if ! has_option "-v" "--voxel-size" "$@"; then
    job_defaults+=("-v" "2.0")
fi
if ! has_option "-n" "--topn" "$@"; then
    job_defaults+=("-n" "1")
fi
if ! has_option "-w" "--workers" "$@"; then
    job_defaults+=("-w" "4")
fi
if ! has_option "" "--local-refine-iters" "$@"; then
    job_defaults+=("--local-refine-iters" "20")
fi

for idx in "${!names[@]}"; do
    name="${names[$idx]}"
    map_path="${map_paths[$idx]}"
    pdb_path="${pdb_paths[$idx]}"
    out_dir="${job_dir}/fit_multi/${name}"

    echo "[$((idx + 1))/${#names[@]}] Running $name"
    "$run_multi_path" "$map_path" "$pdb_path" -o "$out_dir" "${job_defaults[@]}" "$@" -r "$resolution"
done
