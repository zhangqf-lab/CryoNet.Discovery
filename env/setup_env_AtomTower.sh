#!/bin/bash
set -eo pipefail

CONDA_BASE=../miniconda3
CONDA=$CONDA_BASE/bin/conda
ENV_NAME=AtomTower
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE=$PROJECT_DIR/AtomTower_env.log

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC} $*" | tee -a $LOG_FILE; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*" | tee -a $LOG_FILE; }
error() { echo -e "${RED}[ERROR]${NC} $*" | tee -a $LOG_FILE; exit 1; }

echo "=============================================="
echo "  AtomTower cu121 environment setup script"
echo "  Supported architectures: sm_90 (L20Z), sm_80 (A100), sm_86, and others"
echo "  Start time: $(date)"
echo "  Log file: $LOG_FILE"
echo "=============================================="
> $LOG_FILE

# =============================================================================
# Step 1: Configure conda to use Tsinghua mirrors
# Remove defaults to avoid ToS-related issues
# channel_priority: flexible
# pytorch-cuda is only available through the pytorch channel, while
# openmm/biopython come from conda-forge, so flexible resolution is required
# =============================================================================
info "[Step 1/6] Configuring conda to use Tsinghua mirrors..."
echo "channels:" > $CONDA_BASE/.condarc
cat > ~/.condarc << 'EOF'
channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/
show_channel_urls: true
ssl_verify: false
channel_priority: flexible
EOF

# =============================================================================
# Step 2: Generate AtomTower.yml
# PyTorch is excluded here and will be installed later from pip wheels
# The conda pytorch channel depends on the nvidia channel, which is not mirrored
# by Tsinghua, so pip wheels are used instead
# The wheels already bundle all required CUDA libraries
# =============================================================================
info "[Step 2/6] Generating AtomTower.yml..."
cat > $PROJECT_DIR/AtomTower.yml << 'EOF'
name: AtomTower
channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/

dependencies:
  - python=3.8
  - pip
  - numpy=1.24.*
  - scipy=1.7.*
  - pandas=1.3.*
  - scikit-learn=1.0.*
  - joblib=1.1.*
  - threadpoolctl=2.2.*
  - setuptools
  - wheel
  - ninja
  - cmake
  - blas=1.0=mkl
  - mkl=2021.4.*
  - intel-openmp=2021.4.*
  - mkl-service=2.4.*
  - mkl_fft=1.3.*
  - mkl_random=1.2.*
  - biopython=1.81
  - openmm=7.6.*
  - pdbfixer=1.8.*
  - fftw=3.3.*
  - mrcfile=1.4.*
  - pillow=9.4.*
  - matplotlib=3.5.*
  - tqdm=4.65.*
  - pyyaml=6.0
  - requests=2.28.*
  - typing_extensions=4.5.*
  - filelock=3.12.*
  - packaging=23.0
  - certifi=2022.12.*
  - cffi=1.15.*
  - charset-normalizer=2.0.*
  - cryptography=39.0.*
  - idna=3.4
  - pyopenssl=23.0.*
  - pysocks=1.7.*
  - urllib3=1.26.*
  - six=1.16.*
  - libtiff
EOF

# =============================================================================
# Step 3: Create the conda environment if it does not already exist
# =============================================================================
info "[Step 3/6] Checking or creating the conda environment..."
if $CONDA env list | grep -q "^${ENV_NAME} \|^${ENV_NAME}$"; then
    warn "Environment ${ENV_NAME} already exists. Skipping creation. To rebuild it, run:"
    warn "  $CONDA env remove -n ${ENV_NAME} --yes"
else
    $CONDA env create -f $PROJECT_DIR/AtomTower.yml 2>&1 | tee -a $LOG_FILE \
        || error "Failed to create the conda environment. See $LOG_FILE for details."
    info "Conda environment ${ENV_NAME} has been created successfully."
fi

# Pillow expects libtiff.so.5 at build time, while conda provides libtiff.so.6
# Create a compatibility symlink if needed
LIBTIFF6=$CONDA_BASE/envs/$ENV_NAME/lib/libtiff.so.6
LIBTIFF5=$CONDA_BASE/envs/$ENV_NAME/lib/libtiff.so.5
if [ -f "$LIBTIFF6" ] && [ ! -e "$LIBTIFF5" ]; then
    ln -s "$LIBTIFF6" "$LIBTIFF5"
    info "Created symlink: libtiff.so.5 -> libtiff.so.6"
fi

# Define absolute paths inside the environment so execution does not depend on
# conda activate successfully updating PATH
CONDA_ENV_PIP=$CONDA_BASE/envs/$ENV_NAME/bin/pip
CONDA_ENV_PYTHON=$CONDA_BASE/envs/$ENV_NAME/bin/python

# =============================================================================
# Step 4: Activate the environment and configure pip to use the Aliyun mirror
# Configure the mirror before installing any pip packages so everything is
# pulled through the domestic mirror
# =============================================================================
info "[Step 4/6] Activating the environment and configuring the Aliyun pip mirror..."
source $CONDA_BASE/etc/profile.d/conda.sh
export MKL_INTERFACE_LAYER=LP64
export MKL_THREADING_LAYER=GNU
conda activate $ENV_NAME

$CONDA_ENV_PIP config set global.index-url https://mirrors.aliyun.com/pypi/simple/ 2>&1 | tee -a $LOG_FILE
$CONDA_ENV_PIP config set global.trusted-host mirrors.aliyun.com 2>&1 | tee -a $LOG_FILE
$CONDA_ENV_PIP config set global.timeout 300 2>&1 | tee -a $LOG_FILE

# =============================================================================
# Step 4.1: Install PyTorch 2.1.2 (CUDA 12.1) from pip wheels
# Supported architectures: sm_50, sm_60, sm_70, sm_75, sm_80, sm_86, sm_90
# This covers GPUs such as A100 and L20Z
# The wheels bundle the required CUDA libraries and do not depend on the system
# CUDA version or the conda nvidia channel
# =============================================================================
info "[Step 4.1/6] Installing PyTorch 2.1.2 (cu121 wheel)..."
$CONDA_ENV_PIP install \
    torch==2.1.2 \
    torchvision==0.16.2 \
    torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cu121 \
    --extra-index-url https://mirrors.aliyun.com/pypi/simple/ \
    2>&1 | tee -a $LOG_FILE \
    || error "Failed to install PyTorch. See $LOG_FILE for details."

# =============================================================================
# Step 4.5: Install pip packages after the mirror has been configured
# The original script installed pip packages during conda env creation, before
# the pip mirror was configured
# torchelastic is intentionally omitted because torch 2.x already includes
# torch.distributed.elastic
# =============================================================================
info "[Step 4.5/6] Installing pip packages through the Aliyun mirror..."
$CONDA_ENV_PIP install \
    absl-py==1.4.0 \
    anyio==3.7.1 \
    bio==1.5.9 \
    biothings-client==0.3.0 \
    blessed==1.20.0 \
    contextlib2==21.6.0 \
    cycler==0.11.0 \
    dm-tree==0.1.8 \
    dnspython==2.3.0 \
    exceptiongroup==1.2.2 \
    foldcomp==0.0.7 \
    fonttools==4.38.0 \
    fsspec==2023.1.0 \
    gpustat==1.1.1 \
    gprofiler-official==1.0.0 \
    h11==0.14.0 \
    h5py==3.8.0 \
    httpcore==0.17.3 \
    httpx==0.24.1 \
    huggingface-hub==0.16.4 \
    importlib-metadata==6.7.0 \
    kiwisolver==1.4.4 \
    ml-collections==0.1.1 \
    mygene==3.2.2 \
    nvidia-ml-py==12.535.108 \
    opentsne==1.0.0 \
    platformdirs==3.2.0 \
    pooch==1.7.0 \
    psutil==5.9.5 \
    pyparsing==3.0.9 \
    python-dateutil==2.8.2 \
    python-etcd==0.4.5 \
    pytz==2023.3 \
    regex==2023.10.3 \
    safetensors==0.4.1 \
    sniffio==1.3.1 \
    tokenizers==0.13.3 \
    transformers==4.30.2 \
    wcwidth==0.2.6 \
    zipp==3.15.0 \
    2>&1 | tee -a $LOG_FILE \
    || error "Failed to install pip packages. See $LOG_FILE for details."

# =============================================================================
# Step 5: Patch torch's strict CUDA version check (raise -> warn)
# torch 2.1.2 (cu121) and system CUDA 12.8 are both in the 12.x family, and
# minor version differences can still trigger the built-in check
# =============================================================================
info "[Step 5/6] Checking and patching torch's strict CUDA version check..."
CPP_EXT=$CONDA_BASE/envs/$ENV_NAME/lib/python3.8/site-packages/torch/utils/cpp_extension.py
if grep -q "raise RuntimeError(CUDA_MISMATCH_MESSAGE" $CPP_EXT 2>/dev/null; then
    sed -i 's/raise RuntimeError(CUDA_MISMATCH_MESSAGE/warnings.warn(CUDA_MISMATCH_MESSAGE/' $CPP_EXT
    info "Patch applied: the strict CUDA version check now issues a warning instead of raising an error."
elif grep -q "raise RuntimeError.*CUDA.*mismatch\|raise RuntimeError.*CUDA.*version" $CPP_EXT 2>/dev/null; then
    warn "A differently formatted CUDA version check was detected. Please review $CPP_EXT manually."
else
    info "No strict CUDA version check was found, so no patch is needed. Torch 2.x usually already uses warnings."
fi

# =============================================================================
# Step 6: Build and install the CUDA extensions, then configure activate.d to
# set LD_LIBRARY_PATH automatically
# Use the environment's Python directly instead of relying on PATH updates from
# conda activate
# =============================================================================
info "[Step 6/6] Building and installing CUDA extensions (python setup.py install)..."
cd $PROJECT_DIR
rm -rf build/ dist/ *.egg-info/ 2>/dev/null || true

export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$CONDA_BASE/envs/$ENV_NAME/bin:$PATH
export LD_LIBRARY_PATH=$CONDA_BASE/envs/$ENV_NAME/lib/python3.8/site-packages/torch/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}

$CONDA_ENV_PYTHON setup.py install 2>&1 | tee -a $LOG_FILE \
    || error "setup.py install failed. See $LOG_FILE for details."

# Create an activate.d hook so torch libraries such as libc10.so are added to
# LD_LIBRARY_PATH every time the environment is activated
ACTIVATE_D=$CONDA_BASE/envs/$ENV_NAME/etc/conda/activate.d
mkdir -p $ACTIVATE_D
cat > $ACTIVATE_D/torch_lib_path.sh << EOF
export LD_LIBRARY_PATH=$CONDA_BASE/envs/$ENV_NAME/lib/python3.8/site-packages/torch/lib:\${LD_LIBRARY_PATH:-}
EOF
info "activate.d hook written to: $ACTIVATE_D/torch_lib_path.sh"

# =============================================================================
# Verify the installation
# =============================================================================
info "Verifying the installation..."
$CONDA_ENV_PYTHON -c "
import torch, attn_core_inplace_cuda, attn_core
print('torch:        ', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('GPU count:    ', torch.cuda.device_count())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print('GPU 0:        ', props.name, f'sm_{props.major}{props.minor}')
print('attn_core_inplace_cuda: OK')
print('attn_core:    OK')
" 2>&1 | tee -a $LOG_FILE

echo ""
echo "=============================================="
echo -e "${GREEN}  Setup completed successfully!${NC}"
echo "  Completion time: $(date)"
echo ""
echo "  To activate the environment:"
echo "    source $CONDA_BASE/etc/profile.d/conda.sh"
echo "    conda activate $ENV_NAME"
echo "=============================================="
