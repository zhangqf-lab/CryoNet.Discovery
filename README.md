# CryoNet.Discovery

**CryoNet.Discovery identifies protein structures from cryo-EM density maps across resolutions through cross-modal recognition**

CryoNet.Discovery identifies a protein domain in a segmented cryo-EM density map without a query sequence. DensityTower embeds the map. AtomTower provides the precomputed structure embeddings in the density-aware structure embedding database (DateDB). Search returns a ranked list of structural classes. The full inference pipeline fits one representative of each of the first 100 classes and reranks them. It can also produce a fitted model of the winning class.

[Try the web interface](https://cryonet.ai/discovery/)

<p align="center">
  <img src="figs/overview.png?v=20260729" width="800" alt="Overview of CryoNet.Discovery">
</p>

<p align="center">
  <img src="figs/architecture.png?v=20260729" width="800" alt="DensityTower and AtomTower architecture">
</p>

## Quick start

Use Linux x86-64, Conda and a **case-sensitive filesystem**. Some chains differ only by case. Run the examples in the repository root.

```bash
git clone https://github.com/zhangqf-lab/CryoNet.Discovery.git
cd CryoNet.Discovery
curl -fL -o ckpt.zip https://github.com/zhangqf-lab/CryoNet.Discovery/releases/download/ckpt/ckpt.zip
echo 'f062c47db4ac8a6dc79d26718336b965d132e074eaeb37e920a23832f26759a9  ckpt.zip' | sha256sum -c - && unzip -q ckpt.zip

bash env/setup_env_DensityTower_search.sh cpu
conda activate DensityTower_search
bash code/run.sh data example.map cath --device cpu
```

The bundled example runs **network retrieval only**. It writes [structure ranks](results/example_result.tsv) and [class ranks](results/example_result_uniq.tsv). The CPU example returns class `3.40.30.10` first. Use `bash code/run.sh --help` for options.

The [checkpoint archive](https://github.com/zhangqf-lab/CryoNet.Discovery/releases/tag/ckpt) supplies `ckpt/DensityTower.pth`, `ckpt/AtomTower.pth` and four DateDB directories under `ckpt/`. Only load trusted releases. The legacy embedding files use Python pickle. Point `--ckpt` to the extracted directory if stored elsewhere. Building a new gallery requires the separate [AtomTower environment](env/setup_env_AtomTower.sh).

## Full inference

The ranking and fitting stages run as subprocesses in separate Python environments. Keep `DensityTower_search` active. Install the other two environments once and set the executable paths in each new shell.

```bash
bash env/setup_env_DensityTower_search.sh rerank
base="$(conda info --base)/envs"
export DISCOVERY_FEATURE_PYTHON="$base/Discovery_features/bin/python"
export DISCOVERY_FIT_PYTHON="$base/Discovery_fit/bin/python"
```

The installer also accepts `features` and `fit` separately. It refuses to overwrite an environment. To install elsewhere, export `DISCOVERY_ENVS` before installation and use the activation and export commands it prints. The corresponding CLI options are `--feature-python` and `--fit-python`.

### A new query

Provide a single-domain, real-valued MRC map with orthogonal axes, isotropic voxels and positive density. Use the original resolution in ångströms. The directory passed to `--pdb-dir` must contain the original, unfitted domain PDBs of the chosen gallery, named `<structure_ID>.pdb`. These coordinates and the segmented query maps are separate inputs to the checkpoint archive.

```bash
bash code/run.sh /path/to/maps my_domain.mrc cath --resolution 4.2 \
    --pdb-dir /path/to/cath --device cpu --workers 4 --output results/my_domain
```

`--resolution` selects the shared deployment coefficients. Append `--top1-model` for a fitted atomic model. For retrieval alone use `--retrieval-only`. The three-argument command on a full gallery retains the retrieval-only behavior of the original example.

### Reproduce the selected benchmark queries

The four lists under [data_list](data_list) contain **490 domain queries from 219 source maps**. They include all 98 low-resolution queries. At intermediate and high resolution, the subset retains only the 392 queries for which CryoNet.Discovery ranked the reference class first. This selection favors CryoNet.Discovery. The resulting accuracies describe this selected set and cannot estimate accuracy on an independent test set. The benchmark galleries can contain the reference structures. Use these rankings for the selected comparison only.

| Gallery argument | Intermediate/high (≤6 Å) | Low (>6 Å) | DateDB structures | Classes |
| --- | ---: | ---: | ---: | ---: |
| `cath_benchmark` | [309](data_list/intermediatetohigh_cath_bench.txt) | [21](data_list/low_cath_bench.txt) | 8,822 | 164 |
| `scope_benchmark` | [83](data_list/intermediatetohigh_scope_bench.txt) | [77](data_list/low_scope_bench.txt) | 1,961 | 116 |
| `cath` | — | — | 78,481 | 5,689 |
| `scope` | — | — | 29,457 | 4,045 |

Each query row contains the classification system, domain ID, reference class, residue segments, EMDB number and resolution. Preserve leading zeros and chain case. Replace the PDB accession in the domain ID with the EMDB number to obtain the query ID. For example, `6hbc_D_0` from EMD-0180 gives `0180_D_0`. Use separate input directories for each database.

```text
inputs/
    cath_map/emd_5r_chimera_0180_D_0.map
    scope_map/emd_5r_chimera_1261_R_0.map
    cath_benchmark/6hbc_D_0.pdb
    scope_benchmark/2j28_R_0.pdb
    ...
```

Verify the segmented maps against the [input manifest](data_list/benchmark_maps.sha256) before replay. A known map paired with the wrong ID raises an error. A locally regenerated file with a different checksum produces a warning. Such a file needs a separate segmentation and metadata check.

```bash
manifest="$PWD/data_list/benchmark_maps.sha256"
(cd inputs && sha256sum --quiet -c "$manifest")
bash code/run.sh inputs/cath_map emd_5r_chimera_0180_D_0.map cath_benchmark \
    --query-id 0180_D_0 --pdb-dir inputs/cath_benchmark --device cpu --workers 10
```

`--query-id` reads the resolution and selects frozen leave-one-source-map-out coefficients. All domains of that EMDB entry were held out together when estimating those coefficients, across both databases. The coefficients were calibrated on the broader development collection before query selection. They were retained for replay. The reference class is never a ranking input. A new map should use `--resolution`. Substituting deployment coefficients for held-out coefficients changes the protocol.

Change `--device` to `cuda` for the GPU tower. The original CATH and SCOPe galleries are fixed for all queries within each database. CPU fits for the entire set can be lengthy. For a single end-to-end check, the following command also exports the final structure.

```bash
bash code/run.sh inputs/cath_map emd_5r_chimera_7546_D_1.map cath_benchmark \
    --query-id 7546_D_1 --pdb-dir inputs/cath_benchmark --device cpu --workers 10 \
    --top1-model --output results/single
```

The complete set can be processed with this loop. It writes class rankings without the optional structure export.

```bash
set -e
for db in cath scope; do
    for band in intermediatetohigh low; do
        while read -r system domain label segments emdb resolution; do
            id="${emdb}_${domain#*_}"
            bash code/run.sh "inputs/${db}_map" "emd_5r_chimera_${id}.map" "${db}_benchmark" \
                --query-id "$id" --pdb-dir "inputs/${db}_benchmark" --workers 10 --device cpu \
                --output "results/${db}_benchmark" </dev/null
        done < "data_list/${band}_${db}_bench.txt"
    done
done
```

## What the inference code computes

1. **Encode the segmented map.** [DensityTower](code/DensityTower/inference.py) resamples the complete input region at 1 Å, standardizes its values and pads with the minimum value to a cube whose side is a multiple of 48. There is no additional 3σ crop. The input bounding box affects both normalization and padding.
2. **Retrieve classes.** [Search](code/search/search.py) computes the squared Euclidean distance between the 128-component query and each stored vector using float32. It preserves DateDB order for ties. This is the distance used for the main rankings. Raw inner product can change both the selected representatives and the distance features. Each class is represented by its first structure in distance order.
3. **Fit and rerank.** [CryoNet.Fit](data_process/CryoNet.Fit/README.md#discovery-ranking) places one representative from each of the first 100 distinct classes. Its density CC is the Pearson correlation between simulated and experimental density over voxels with positive simulated density. The ranking uses this native CC, scaled by five, and [15 other features](code/search/features.py) covering retrieval rank, relative distance, votes among the nearest five structures, shape and local density. A known out-of-grid fit produces a missing CC. The scorer substitutes the median valid CC of that query. If all fits encounter this specific failure, the density term contributes zero and a warning is emitted. Other fitting errors stop the query.
4. **Apply one score to every candidate.** The [scorer](code/search/rerank.py) uses a float64 dot product with the [frozen coefficient vector](code/search/weights.json) for the corresponding resolution band. Stable descending score order determines the first 100 classes. Classes beyond that pool keep their original order.
5. **Optionally export a model.** `--top1-model` runs after ranking. It [places the first representative](code/search/pose_seed.py) using corrected CPU rotation sampling, searches both directions of the long axis, then [compares members of the winning class](code/search/pose) and refines a rigid pose against the local density. Selection preserves the original atom records, including occupancy and B factors. This step cannot change the ranked classes. It is outside the retrieval and reranking timings. Phenix is used only for external evaluation of displayed models. It is unnecessary for inference.

## Outputs

| Output | Contents |
| --- | --- |
| `*_result_uniq.tsv` | Final class ranking. The first member of each class is the original network representative. Use the class column for Top-1 and Top-5. |
| `*_result.tsv` | Original structure ranking. With reranking, the extra `Reranked structure rank` column moves only the representatives among their original slots. Sort by that column for structure-level average precision. |
| `*_reranked.tsv` | One row per fitted representative, with its original class and structure ranks, native density CC and combined score. A blank CC identifies an imputed value. |
| `*_top1/selected.pdb` and `selection.json` | Optional fitted model and the selected member, initial representative and refinement information. The selected member can differ from the representative. |

The optional model uses every member of the predicted class in retrieval order, skipping byte-identical copies. A member replaces the initial representative if its overlap advantage exceeds 0.005 at ≤6 Å or 0.020 at >6 Å. For low-resolution gains in (0.005, 0.020], both poses are refined. A switch then requires at least 85% aligned coverage of the longer domain and a local correlation gain above 0.005. The thresholds were explored on the selected set.

Use a fresh `--output` directory for each configuration. To generate only the fitted model from a matching completed ranking, use the same segmented map, resolution and gallery.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    "$DISCOVERY_FIT_PYTHON" code/search/place.py inputs/cath_map/emd_5r_chimera_0180_D_0.map 2.78 \
    results/cath_benchmark/emd_5r_chimera_0180_D_0_result_uniq.tsv inputs/cath_benchmark results/0180_D_0_top1
```

## Environments used for verification

| Stage | Platform and Python | Key packages |
| --- | --- | --- |
| CPU DensityTower | Linux, AMD EPYC 9754, Python 3.8.19 | PyTorch 2.0.1 CPU, torchvision 0.15.2, MKL 2021.4, Pillow 9.4.0 |
| GPU DensityTower | Linux, NVIDIA A800-SXM4 40 GB, Python 3.8.8 | PyTorch 2.0.1, torchvision 0.15.2, CUDA 11.7, cuDNN 8.5, Pillow 9.3.0 |
| Retrieval | Both tower environments | NumPy 1.24.4, SciPy 1.10.1, timm 0.4.12, einops 0.3.2, mrcfile 1.3.0 |
| Feature extraction | CPU, Python 3.10.19 | NumPy 2.2.6, SciPy 1.15.3, mrcfile 1.5.4 |
| Fit and optional model | CPU, Python 3.12.13 | [Pinned packages](data_process/CryoNet.Fit/requirements-discovery.txt), including NumPy 2.4.4, SciPy 1.17.1, pyFFTW 0.15.1 and PyTorch 2.11.0+cu128 |

For GPU encoding, install with `bash env/setup_env_DensityTower_search.sh cuda` in a fresh prefix in place of the CPU profile. Both profiles run DensityTower in evaluation mode with float32, autocast and TF32 disabled, and cuDNN benchmarking disabled. CPU inference defaults to eight threads. GPU inference defaults to one host thread. Use `--threads` to override the tower setting. The reference fit always runs on CPU, including when the tower uses CUDA. On hosts with several CUDA installations, check that PyTorch loads the intended runtime and that the NVIDIA driver library is visible. The A800 verification used the environment’s CUDA 11.7 libraries ahead of the system toolkit. `--workers` selects 1–10 parallel scoring workers. For the reference layout, allocate ten physical cores. On Linux with `taskset`, each fitting process is bound to one physical core inside the available CPU set.

For close comparisons, record hardware, software versions, thread counts, input files and gallery order. Floating-point reductions can change near-tied neighbors. FFT planning and local optimization can also change poses. On the same input, AMD EPYC 9754 and Intel Xeon Gold 6448H yielded different fifth-ranked classes in one check while preserving the Top-1 and Top-5 hit status. The fitted examples in Fig. 2F and 2G used the Intel and AMD platforms, respectively. Compare representative IDs, class order and scores separately. Bitwise identity across runs or devices is not guaranteed.

## Preparing inputs from deposited data

Use the archived domain PDBs and segmented maps when available. To reconstruct them, use the corresponding historical mmCIF and map versions. Updates to deposited structures, domain definitions or grid metadata may change the result.

The structures use CATH annotations from 7 February 2023 supplemented on 15 January 2025 and SCOPe release 2.08. For unlabeled training data the original workflow used [KluDo](data_process/kludo). The benchmark uses the annotated entries.

```bash
python data_process/cut_domain.py data_list/cath_DateDB_bench.txt \
    --cif-dir /path/to/mmcif --output-dir inputs/cath_benchmark
python data_process/cut_domain_map.py data_list/intermediatetohigh_cath_bench.txt \
    --map-dir /path/to/whole_maps --pdb-dir inputs/cath_benchmark \
    --output-dir inputs/cath_map --script cath-high.sh
sh cath-high.sh
```

For SCOPe, first extract the domains with `scope_DateDB_bench.txt` into `inputs/scope_benchmark`. Generate and run one ChimeraX script per query list using distinct script names and matching input directories. Whole maps are named `<EMDB number>.map`. The generated ChimeraX commands extract the region within 5 Å of the annotated domain with minimal bounds. This defines the benchmark input once. Do not apply it again to a segmented query. For a new query, provide your own segmented region. The search does not use query-reference coordinates.

The extractor uses Biopython 1.81, requires new output files and reports ambiguous residue boundaries. For a subset use `--ids` with space-separated structure IDs. Full-gallery boundary ambiguities may require manual review of the source annotation.

---

# Citation

Please cite the following work when using CryoNet.Discovery.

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
