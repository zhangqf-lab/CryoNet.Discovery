#!/usr/bin/env bash
# Linux x86-64. Select one tower profile, then install the two scoring stages.
set -euo pipefail
export PYTHONNOUSERSITE=1
unset PYTHONPATH CRYONET_SUP_DIR PIP_EXTRA_INDEX_URL
export PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL="${DISCOVERY_PYPI_URL:-https://pypi.org/simple}"
root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
conda_bin="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "$conda_bin" && -x "$root/miniconda3/bin/conda" ]]; then
    conda_bin="$root/miniconda3/bin/conda"
fi
if [[ -z "$conda_bin" ]]; then
    echo "Install Conda and make conda available on PATH." >&2
    exit 1
fi
base="${DISCOVERY_ENVS:-$("$conda_bin" info --base)/envs}"
mkdir -p "$base"
base="$(cd "$base" && pwd)"

create_env() {
    local prefix="$1"
    shift
    if [[ -e "$prefix" ]]; then
        echo "Already exists: $prefix. Set DISCOVERY_ENVS to use a fresh directory." >&2
        exit 1
    fi
    "$conda_bin" create --yes --prefix "$prefix" --override-channels \
        --no-channel-priority "$@" pip
}

tower() {
    local prefix="$base/DensityTower_search"
    local packages=(-c pytorch -c conda-forge)
    if [[ "$1" == cpu ]]; then
        packages+=(python=3.8.19 pytorch=2.0.1=py3.8_cpu_0 torchvision=0.15.2=py38_cpu
            cpuonly numpy=1.24.4 scipy=1.10.1 pillow=9.4.0)
    else
        packages+=(-c nvidia python=3.8.8 pytorch=2.0.1=py3.8_cuda11.7_cudnn8.5.0_0
            torchvision=0.15.2=py38_cu117 pytorch-cuda=11.7 numpy=1.24.4 scipy=1.10.1 pillow=9.4.0)
    fi
    create_env "$prefix" "${packages[@]}" mkl=2021.4.0
    "$prefix/bin/python" -m pip install einops==0.3.2 timm==0.4.12 \
        mrcfile==1.3.0 biopython==1.81
    if [[ "$1" == cuda ]]; then
        "$prefix/bin/python" -m pip install cmake==3.31.6 lit==18.1.8
    fi
    "$prefix/bin/python" -m pip check
    "$prefix/bin/python" -c 'import torch, torchvision, timm, einops, numpy, scipy, Bio, mrcfile
print("PyTorch", torch.__version__, "CUDA runtime", torch.version.cuda, "NumPy", numpy.__version__)'
    printf 'conda activate %q\n' "$prefix"
}

features() {
    local prefix="$base/Discovery_features"
    create_env "$prefix" -c conda-forge python=3.10.19
    "$prefix/bin/python" -m pip install numpy==2.2.6 scipy==1.15.3 mrcfile==1.5.4
    "$prefix/bin/python" -m pip check
    "$prefix/bin/python" -c 'import numpy, scipy, mrcfile'
    printf 'export DISCOVERY_FEATURE_PYTHON=%q\n' "$prefix/bin/python"
}

fit() {
    local prefix="$base/Discovery_fit"
    create_env "$prefix" -c conda-forge python=3.12.13
    "$prefix/bin/python" -m pip install -r "$root/data_process/CryoNet.Fit/requirements-discovery.txt"
    "$prefix/bin/python" -m pip check
    "$prefix/bin/python" "$root/data_process/CryoNet.Fit/runner.py" multi --help >/dev/null
    printf 'export DISCOVERY_FIT_PYTHON=%q\n' "$prefix/bin/python"
}

usage() {
    echo "Usage: bash $0 [cpu|cuda] [rerank] or bash $0 [rerank|features|fit]" >&2
    exit 2
}

if (( $# > 1 )); then
    [[ $# == 2 && ( "$1" == cpu || "$1" == cuda ) && "$2" == rerank ]] || usage
    tower "$1"
    features
    fit
    "$conda_bin" env config vars set --prefix "$base/DensityTower_search" \
        DISCOVERY_FEATURE_PYTHON="$base/Discovery_features/bin/python" \
        DISCOVERY_FIT_PYTHON="$base/Discovery_fit/bin/python"
    printf 'conda activate %q\n' "$base/DensityTower_search"
    exit 0
fi

case "${1:-cpu}" in
    cpu|cuda) tower "${1:-cpu}" ;;
    rerank) features; fit ;;
    features) features ;;
    fit) fit ;;
    *) usage ;;
esac
