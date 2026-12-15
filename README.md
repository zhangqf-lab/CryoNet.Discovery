# CryoNet.Discovery

**CryoNet.Discovery identifies protein structures from cryo-EM density maps across resolutions through cross-modal recognition**

CryoNet.Discovery is a deep learning framework for identifying protein structural domains directly from cryo-EM density maps without requiring sequence information.

It identifies structural domains at low resolutions by embedding density maps and protein domains into a shared representation space and performing similarity search against a <u>D</u>ensity-<u>a</u>ware s<u>t</u>ructure <u>e</u>mbedding <u>D</u>ata<u>b</u>ase (DateDB).

> **Try it online:** Use the [CryoNet.Discovery web interface](https://cryonet.ai/discovery/) to submit a density map and explore retrieval results without setting up the local environment.

> DateDB is a prebuilt retrieval database containing precomputed atomic structure embeddings for protein domains annotated under **CATH** or **SCOPe**.

<p align="center">
  <img src="figs/overview.png?v=20260729" width="800">
</p>

<p align="center">
<b>Overview of CryoNet.Discovery.</b>
</p>

CryoNet.Discovery uses a dual-encoder framework:

- **DensityTower** encodes cryo-EM density maps into density embeddings
- **AtomTower** encodes protein domains into atomic structure embeddings
- The **search module** retrieves structurally similar domains from DateDB by squared Euclidean distance
- **CryoNet.Fit** fits class representatives for optional reranking

<p align="center">
  <img src="figs/architecture.png?v=20260729" width="800">
</p>

<p align="center">
  <b>The architecture of CryoNet.Discovery.</b>
</p>

---

# Overview

CryoNet.Discovery provides:

- Sequence-independent structure identification
- Domain-level structural recognition
- Support for low-resolution cryo-EM maps (6-10 Å)
- Optional reranking of the first 100 distinct classes
- Precomputed <u>D</u>ensity-<u>a</u>ware s<u>t</u>ructure <u>e</u>mbedding <u>D</u>ata<u>b</u>ase (DateDB)

---

# Quick start

Use Linux x86-64 and a case-sensitive filesystem. Chain IDs can differ only by case. Run commands from the repository root after cloning.

```bash
# Step 1: Clone the repository
git clone https://github.com/zhangqf-lab/CryoNet.Discovery.git
cd CryoNet.Discovery

# Step 2: Skip this step if Conda is already installed
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p "$PWD/miniconda3"
source ./miniconda3/etc/profile.d/conda.sh

# Step 3: Install retrieval only. Append "cpu rerank" to include fitting and reranking.
bash env/setup_env_DensityTower_search.sh

# Step 4: Download and verify checkpoints and DateDB
wget https://github.com/zhangqf-lab/CryoNet.Discovery/releases/download/ckpt/ckpt.zip
echo 'f062c47db4ac8a6dc79d26718336b965d132e074eaeb37e920a23832f26759a9  ckpt.zip' | sha256sum -c - && unzip -q ckpt.zip

# Step 5: Activate the DensityTower_search environment
conda activate DensityTower_search

# Step 6: Run inference
bash code/run.sh ./data example.map cath --device cpu --output results/current

# Step 7: Check the first five classes
head -n 6 results/current/example_result_uniq.tsv | cut -f1,3
```

This example runs retrieval only. On the reference CPU, the top structure is `6e0f_C_0` (class `3.40.30.10`). For fitting, see [Reranking](#reranking).

---

# Repository Structure

```text
CryoNet.Discovery/
│
├── ckpt/                                   # pretrained model checkpoints
│   ├── cath/                               # CATH DateDB
│   ├── cath_benchmark/                     # CATH benchmark DateDB
│   ├── scope/                              # SCOPe DateDB
│   ├── scope_benchmark/                    # SCOPe benchmark DateDB
│
├── code/
│   ├── AtomTower/                          # AtomTower code
│   ├── DensityTower/                       # DensityTower code
│   ├── search/                             # Search module
│   └── run.sh                              # main inference script
│
├── data/                                   # input data directory
│   └──  example.map
│
├── data_list/                              # dataset metadata
│   ├── cath_DateDB_full.txt                # CATH DateDB list
│   ├── cath_DateDB_bench.txt               # CATH benchmark DateDB list
│   ├── scope_DateDB_full.txt               # SCOPe DateDB list
│   └── scope_DateDB_bench.txt              # SCOPe benchmark DateDB list
│
├── data_process/                           # data preprocessing tools
│   ├── cut_domain_map.py
│   ├── cut_domain.py
│   ├── kludo/                              # KluDo code
│   └── CryoNet.Fit/                        # rigid-body fitting of structures into cryo-EM maps
│
├── figs/                                   # figures
│
├── results/                                # inference outputs
│
├── env/                                    # environment setup scripts
│   ├── setup_env_DensityTower_search.sh    # Conda environment for DensityTower and search module
│   ├── setup_env_AtomTower.sh              # Conda environment for AtomTower
│   ├── setup.py                            # setup script for installing third-party modules required by AtomTower
│   └── attn_core/                          # attn_core implementation adapted from OpenFold
│
└── README.md
```
---

# Installation

## 1. Clone repository

```bash
git clone https://github.com/zhangqf-lab/CryoNet.Discovery.git
cd CryoNet.Discovery
```

## 2. Setup Conda Environments

This project consists of multiple modules, each requiring a separate Conda environment.

| Environment         | Purpose                                             | Required    |
|---------------------|-----------------------------------------------------|-------------|
| DensityTower_search | Density model inference + Retrieval module          | ✅ Yes      |
| Discovery_features  | Reranking features and scores                      | Reranking   |
| Discovery_fit       | CPU fitting and optional model refinement          | Reranking   |
| AtomTower           | DateDB construction                                 | ❌ Optional |

> If you only want to run retrieval with the provided pretrained models and downloadable DateDB, you only need `DensityTower_search`.

### Create Environments

#### Environment Setup

Skip this step if Conda is already installed. The optional AtomTower installer expects Miniconda under `./miniconda3`.

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p "$PWD/miniconda3"
source ./miniconda3/etc/profile.d/conda.sh
```

#### DensityTower environment + Retrieval environment:

```bash
bash env/setup_env_DensityTower_search.sh
conda activate DensityTower_search
```

The default is CPU. For GPU encoding, pass `cuda` to the installer and use `--device cuda` for inference. The installer requires fresh environment paths. If you set `DISCOVERY_ENVS` to a custom directory, activate the absolute path printed by the installer. Set `DISCOVERY_PYPI_URL` to use a mirror instead of PyPI.

#### Reranking environments (Optional)

For a fresh installation, the following command creates all three inference environments in one step. Skip the retrieval-only installation above. Replace `cpu` with `cuda` for GPU encoding. Activating the search environment sets both Python paths automatically.

```bash
bash env/setup_env_DensityTower_search.sh cpu rerank
conda activate DensityTower_search
```

If you already installed retrieval only, add the two environments once and export their paths in each shell.

```bash
bash env/setup_env_DensityTower_search.sh rerank
base="${DISCOVERY_ENVS:-$(conda info --base)/envs}"
export DISCOVERY_FEATURE_PYTHON="$base/Discovery_features/bin/python"
export DISCOVERY_FIT_PYTHON="$base/Discovery_fit/bin/python"
```

#### AtomTower environment (Optional):

Only required if you need to build a new DateDB.

```bash
cd env
bash setup_env_AtomTower.sh
cd ..
```

The `attn_core` CUDA extension is adapted from [OpenFold](https://github.com/aqlaboratory/openfold).

### Environment Requirements

We verified inference on the following systems.

| Stage | Platform and Python | Key packages |
| --- | --- | --- |
| CPU DensityTower | Linux, AMD EPYC 9754, Python 3.8.19 | PyTorch 2.0.1 CPU, torchvision 0.15.2, MKL 2021.4, Pillow 9.4.0 |
| GPU DensityTower | Linux, NVIDIA A800-SXM4 40 GB, Python 3.8.8 | PyTorch 2.0.1, torchvision 0.15.2, CUDA 11.7, cuDNN 8.5, Pillow 9.4.0 |
| Retrieval | Both tower environments | NumPy 1.24.4, SciPy 1.10.1, timm 0.4.12, einops 0.3.2, mrcfile 1.3.0 |
| Feature extraction | CPU, Python 3.10.19 | NumPy 2.2.6, SciPy 1.15.3, mrcfile 1.5.4 |
| Fit and optional model | CPU, Python 3.12.13 | [Pinned packages](data_process/CryoNet.Fit/requirements-discovery.txt), including NumPy 2.4.4, SciPy 1.17.1, pyFFTW 0.15.1 and PyTorch 2.11.0+cu128 |

DensityTower uses float32 with autocast, TF32 and cuDNN benchmarking disabled. CPU inference defaults to eight threads. CUDA inference uses one host thread. The A800 run used the environment's CUDA 11.7 libraries ahead of the system toolkit. Fitting always runs on CPU. For the reference configuration, allocate ten physical cores and use `--workers 10`.

Hardware, thread counts and FFT planning can affect close rankings and refined coordinates. In one check, AMD EPYC 9754 and Intel Xeon Gold 6448H differed on the fifth class. The fitted examples in Fig. 2F and 2G used Intel and AMD respectively.

### Additional Requirements

- CUDA Toolkit (`nvcc`) is required for compiling the optional AtomTower extensions
- Internet connection is required for dependency installation
- Conda is recommended for environment management
- A GPU with at least `20 GB` VRAM is recommended for CUDA inference.

## 3. Download pretrained checkpoint and DateDB

Download the complete checkpoint and DateDB bundle (`ckpt.zip`) from the [checkpoint release](https://github.com/zhangqf-lab/CryoNet.Discovery/releases/tag/ckpt), then verify and extract it as shown in [Quick start](#quick-start). DateDB uses Python pickle, so load only trusted files.

| File                                 | Size      |
|--------------------------------------|-----------|
| DensityTower & AtomTower checkpoints | 1.40 GB   |
| CATH benchmark DateDB                | 34.49 MB  |
| SCOPe benchmark DateDB               | 7.66 MB   |
| Full CATH DateDB                     | 306.83 MB |
| Full SCOPe DateDB                    | 115.02 MB |

### 🚨 Usage notes

- Only `DensityTower` and the `DensityTower_search` environment are required to perform retrieval with the provided DateDB.
- For exhaustive search coverage, please download and use the `Full CATH DateDB` or `Full SCOPe DateDB`.
- If you want to build or extend DateDB yourself, please download `AtomTower` and install the `AtomTower` environment.
- The checkpoints and DateDB require approximately `2 GB` of disk space.

## 4. Expected directory layout

```text
CryoNet.Discovery/
└── ckpt/
    ├── AtomTower.pth
    ├── DensityTower.pth
    ├── cath/
    ├── scope/
    ├── cath_benchmark/
    └── scope_benchmark/
```

## 5. Usage

### Run inference using:

```bash
bash code/run.sh {input_data_dir} {input_data_name} {search_dataset}
```

### Arguments:

| Argument        | Description                         |
| --------------- | ----------------------------------- |
| input_data_dir  | directory containing density map    |
| input_data_name | density map filename (.map or .mrc) |
| search_dataset  | cath, scope, cath_benchmark or scope_benchmark |

> `cath`: search against the Full CATH DateDB
>
> `scope`: search against the Full SCOPe DateDB
>
> Use `cath_benchmark` or `scope_benchmark` for the smaller galleries. For retrieval alone on these galleries, add `--retrieval-only`.

### Example

```bash
bash code/run.sh ./data example.map cath --device cpu --output results/current
```

### Input

The input file should be a cryo-EM density map in `.map` or `.mrc` format.

> Before running inference, the input map should be pre-segmented to approximately cover a single domain region.

Use a real-valued map with isotropic voxels, orthogonal axes and positive density. DensityTower resamples the full segment at 1 Å, standardizes the values and pads with the minimum value to a cube with side length divisible by 48. An extra crop changes the input.

### Reranking

For a new map, provide the original resolution in Å and the directory of unfitted domain PDBs for the selected DateDB, named `<structure_ID>.pdb`. Supply maps and coordinates separately from the checkpoint archive. Install the [reranking environments](#reranking-environments-optional) first.

```bash
bash code/run.sh /path/to/maps my_domain.mrc cath --resolution 4.2 \
    --pdb-dir /path/to/cath --device cpu --workers 10 --output results/my_domain
```

With `--resolution` alone, reranking uses shared deployment weights. For an archived query, add `--query-id` to select weights calibrated with all domains of that EMDB entry held out across both databases.

```bash
bash code/run.sh inputs/cath_map emd_5r_chimera_7546_D_1.map cath_benchmark \
    --query-id 7546_D_1 --resolution 3.8 --pdb-dir inputs/cath_benchmark \
    --device cpu --workers 10 --top1-model --output results/single
```

For automatic resolution lookup and map verification, replace `--resolution 3.8` with `--data-dir /path/to/query_lists`. This optional directory (default `data_list`) must supply `intermediatetohigh_<database>_bench.txt`, `low_<database>_bench.txt` and `benchmark_maps.sha256`. If providing the resolution directly, check the query ID and map yourself.

1. Search ranks 128-component embeddings by squared L2 distance in float32, preserving DateDB order for ties.
2. [CryoNet.Fit](data_process/CryoNet.Fit/README.md#discovery-ranking) fits the nearest structure from each of the first 100 distinct classes. The [scorer](code/search/rerank.py) combines five times the native density CC with [15 retrieval, shape and local density features](code/search/features.py) using float64 and [weights](code/search/weights.json) for ≤6 Å or >6 Å. The remaining classes keep their original order.
3. Optionally, `--top1-model` compares members of the winning class and refines the selected pose after ranking. Inference does not require Phenix.

### Output

The retrieval example writes to `results/current/`. The two older TSVs in `results/` illustrate the file format only. Use a fresh `--output` directory for each run.

Typical output includes:

```text
results/current/
├── example_result_uniq.tsv          # rank list after merging by domain type
└── example_result.tsv               # rank list before merging by domain type
```

> For most users, `example_result_uniq.tsv` is the recommended output file because it merges redundant hits by domain type.

Reranking writes representative scores to `*_reranked.tsv` and adds a `Reranked structure rank` column to `*_result.tsv`. The optional fitted model and its metadata are in `*_top1/selected.pdb` and `*_top1/selection.json`.

---

# Preprocessing for training data

## Domain annotation and boundary prediction

Domain-level atomic structures were derived from either curated domain annotations or predicted domain boundaries, depending on data availability.

### Labeled data

For labeled atomic structures, domain annotations were collected from established protein domain classification systems:
- CATH: the primary annotations were taken from `CATH v20230207`, with `CATH v20250115` used as a supplementary update.
- SCOPe: annotations were obtained from `SCOPe release 2.08 (2021-07-29)`.

### Unlabeled data

For unlabeled atomic structures, domain boundaries were predicted using `KluDo`. The implementation is provided in `./data_process/kludo`, and the original codebase is also available at https://github.com/taherimo/kludo.

## Domain structure splitting

```bash
python data_process/cut_domain.py data_list/cath_DateDB_bench.txt \
    --cif-dir /path/to/mmcif --output-dir inputs/cath_benchmark
```
- Used to split a full atomic structure into domain-level atomic structures.

## Density region segmentation

```bash
python data_process/cut_domain_map.py /path/to/query_list.txt \
    --map-dir /path/to/whole_maps --pdb-dir inputs/cath_benchmark \
    --output-dir inputs/cath_map --script cath-high.sh
sh cath-high.sh
```
- ChimeraX extracts the region within 5 Å of each annotated domain in the whole map. Supply a six-column list with database, domain ID, class, residue segments, EMDB number and resolution. Skip this step for a pre-segmented map.

## Atomic structure fitting

`CryoNet.Fit` performs rigid-body fitting of atomic structures into cryo-EM density maps using FFT-based global search and local map-guided refinement. It supports single-structure, multi-structure, and job-directory workflows.

The implementation, installation instructions, and usage examples are available in [`data_process/CryoNet.Fit`](data_process/CryoNet.Fit/README.md).

---

# Citation

If you use CryoNet.Discovery, please cite:

### CryoNet.Discovery

Dai, M., Xu, K., Fei, Y., Zhang, Y., Yang, R., Lei, J., & Zhang, Q. C. (2026). CryoNet.Discovery identifies protein structures from cryo-EM density maps across resolutions through cross-modal recognition. *LangTaoSha Preprint Server*. [https://doi.org/10.65215/LTSpreprints.2026.07.27.000296](https://doi.org/10.65215/LTSpreprints.2026.07.27.000296)

```bibtex
@article{dai2026cryonetdiscovery,
  title={CryoNet.Discovery Identifies Protein Structures from Cryo-EM Density Maps across Resolutions through Cross-Modal Recognition},
  author={Dai, Muzhi and Xu, Kui and Fei, Yuhan and Zhang, Yunjian and Yang, Ruiyun and Lei, Jianlin and Zhang, Qiangfeng Cliff},
  journal={LangTaoSha Preprint Server},
  year={2026},
  doi={10.65215/LTSpreprints.2026.07.27.000296}
}
```

### CryoDomain

```bibtex
@inproceedings{dai2025cryodomain,
  title={CryoDomain: Sequence-free Protein Domain Identification from Low-resolution Cryo-EM Density Maps},
  author={Dai, Muzhi and Dong, Zhuoer and Fu, Weining and Xu, Kui and Zhang, Qiangfeng Cliff},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={39},
  number={1},
  pages={119--127},
  year={2025},
  doi={https://doi.org/10.1609/aaai.v39i1.31987}
}
```

---
