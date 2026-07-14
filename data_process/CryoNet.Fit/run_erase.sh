#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  ./run_erase.sh <model.pdb|model.cif> <map.mrc> <out.mrc> [resolution]

Arguments:
  model       Input PDB/CIF/MMCIF structure file.
  map         Input MRC map file.
  out         Output erased MRC map file.
  resolution  Optional map simulation resolution, default: 3.0

Example:
  ./run_erase.sh tests/data/map_cf_fit.pdb tests/data/map.mrc /tmp/erased.mrc 3.0
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ $# -lt 3 || $# -gt 4 ]]; then
    usage >&2
    exit 2
fi

pdbpath="$1"
mappath="$2"
outpath="$3"
resolution="${4:-3.0}"

if [[ ! -f "$pdbpath" ]]; then
    echo "error: structure file not found: $pdbpath" >&2
    exit 1
fi

if [[ ! -f "$mappath" ]]; then
    echo "error: map file not found: $mappath" >&2
    exit 1
fi

python - "$pdbpath" "$mappath" "$outpath" "$resolution" <<'PY'
import sys

from cryonet.libs.density.eraser import erase_map_with_pdb


pdbpath, mappath, outpath, resolution = sys.argv[1:]
erase_map_with_pdb(pdbpath, mappath, outpath, resolution=float(resolution))
PY
