#!/bin/bash
set -euo pipefail

CONDA_BASE=../miniconda3
CONDA=$CONDA_BASE/bin/conda
ENV_NAME=DensityTower_search
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE=$PROJECT_DIR/DensityTower_search_env.log

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC} $*" | tee -a $LOG_FILE; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*" | tee -a $LOG_FILE; }
error() { echo -e "${RED}[ERROR]${NC} $*" | tee -a $LOG_FILE; exit 1; }

echo "=============================================="
echo "  Combined environment setup for search + DensityTower"
echo "  Start time: $(date)"
echo "  Log file: $LOG_FILE"
echo "=============================================="
> $LOG_FILE

# =============================================================================
# Step 1: Configure conda to use Tsinghua mirrors
# Fix 1: Remove the built-in defaults entry from $CONDA_BASE/.condarc so it
# does not override the user-level configuration
# Fix 2: Set channel_priority to strict to reduce cross-channel HTTP requests
# =============================================================================
info "[Step 1/4] Configuring conda to use Tsinghua mirrors..."
echo "channels:" > $CONDA_BASE/.condarc
cat > ~/.condarc << 'EOF'
channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch/
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/
show_channel_urls: true
ssl_verify: false
channel_priority: strict
EOF

# =============================================================================
# Step 2: Generate the merged DensityTower_search.yml
# Conda packages only, with pip packages installed separately afterward
# =============================================================================
info "[Step 2/4] Generating the merged DensityTower_search.yml..."
cat > $PROJECT_DIR/DensityTower_search.yml << 'EOF'
name: DensityTower_search
channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch/
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/

dependencies:
  - python=3.8
  - pip
  - setuptools=68.2.2
  - wheel=0.41.2

  - pytorch=2.0.1
  - torchvision=0.15.2
  - torchaudio=2.0.2
  - cudatoolkit=11.7

  - numpy=1.24.4
  - scipy=1.10.1
  - pandas=2.0
  - scikit-learn=1.2

  - blas=1.0=mkl
  - mkl=2021.4.0
  - mkl-service=2.4.0
  - mkl_fft=1.3.1
  - mkl_random=1.2.2
  - intel-openmp=2021.4.0

  - ninja=1.10.2
  - ninja-base=1.10.2
  - cmake

  - pillow
  - ffmpeg

  - requests=2.31.0
  - pysocks=1.7.1
  - certifi=2024.2.2
  - charset-normalizer=2.0.4
  - idna=3.4
  - urllib3=2.1.0

  - filelock=3.13.1
  - jinja2=3.1.3
  - markupsafe=2.1.3
  - networkx=3.1
  - sympy=1.12
  - mpmath=1.3.0
  - typing_extensions=4.9.0

  - six=1.16.0
EOF

# =============================================================================
# Step 3: Remove the old environment if it exists, then create a new one
# =============================================================================
info "[Step 3/4] Creating the conda environment (this may take 10-30 minutes)..."
if $CONDA env list | grep -q "^${ENV_NAME} \|^${ENV_NAME}$"; then
    warn "Existing environment ${ENV_NAME} detected. Removing it now..."
    $CONDA env remove -n $ENV_NAME --yes 2>&1 | tee -a $LOG_FILE
fi

$CONDA env create -f $PROJECT_DIR/DensityTower_search.yml 2>&1 | tee -a $LOG_FILE \
    || error "Failed to create the conda environment. See $LOG_FILE for details."

info "Conda environment ${ENV_NAME} has been created successfully."

# =============================================================================
# Step 4: Activate the environment and configure pip to use the Aliyun mirror
# =============================================================================
info "[Step 4/4] Activating the environment and configuring the Aliyun pip mirror..."
source $CONDA_BASE/etc/profile.d/conda.sh
export MKL_INTERFACE_LAYER=LP64
export MKL_THREADING_LAYER=GNU
conda activate $ENV_NAME

pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/ 2>&1 | tee -a $LOG_FILE
pip config set global.trusted-host mirrors.aliyun.com 2>&1 | tee -a $LOG_FILE
pip config set global.timeout 300 2>&1 | tee -a $LOG_FILE

# =============================================================================
# Step 4.5: Install pip packages after the mirror has been configured
# =============================================================================
info "[Step 4.5/4] Installing pip packages through the Aliyun mirror..."
pip install \
    einops==0.3.2 \
    timm==0.4.12 \
    h5py==3.11.0 \
    safetensors==0.4.1 \
    matplotlib==3.7.5 \
    contourpy==1.1.1 \
    cycler==0.12.1 \
    fonttools==4.51.0 \
    kiwisolver==1.4.5 \
    pyparsing==3.1.2 \
    python-dateutil==2.9.0.post0 \
    mrcfile==1.3.0 \
    tqdm==4.60.0 \
    packaging==24.0 \
    importlib-resources==6.4.0 \
    zipp==3.18.1 \
    faiss-cpu==1.7.4 \
    2>&1 | tee -a $LOG_FILE \
    || error "Failed to install pip packages. See $LOG_FILE for details."

# =============================================================================
# Verify the installation
# =============================================================================
info "Verifying the installation..."
python -c "
import torch
import numpy, scipy, sklearn, faiss, pandas
import einops, timm, h5py, matplotlib, mrcfile

print('torch:        ', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('numpy:        ', numpy.__version__)
print('scipy:        ', scipy.__version__)
print('scikit-learn: ', sklearn.__version__)
print('pandas:       ', pandas.__version__)
print('faiss:         OK')
print('einops:        OK')
print('timm:          OK')
print('h5py:          OK')
print('matplotlib:    OK')
print('mrcfile:       OK')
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
