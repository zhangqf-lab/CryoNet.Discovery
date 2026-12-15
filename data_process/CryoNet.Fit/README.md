# CryoNet.Fit

CryoNet.Fit performs rigid-body fitting of atomic structures into cryo-EM density maps. It combines FFT-based global search with local map-guided refinement, and supports single-structure, multi-structure, and job-directory workflows.

## Algorithm Highlights

- FFT global search over rotations and translations. Candidate poses are searched on a resampled grid and scored with the built-in vector-product (`V`) method.
- Legacy O/C/P/L scoring transforms are preserved only as reference code in `cryonet/libs/density/scoring_modes_backup.py`; runtime entrypoints no longer expose mode selection.
- ChimeraX-style local refinement. After the global search, candidate poses are refined by density CC, then by continuous atom-map trilinear sampling against the original MRC, then polished again by final CC.
- Final scoring uses the original map. The search map is copied, thresholded, boxed, and resampled separately so final `corr` is not polluted by search-grid preprocessing.
- Accuracy-preserving fast defaults for job runs. `run_job.sh` defaults to `-t 0 -v 2.0 -n 1 -w 4 --local-refine-iters 20`, while V scoring is always used internally.
- Batched GPU search for multi-structure runs. Vector-product search uses a sparse target representation and batched GPU FFTs to reduce Python/kernel launch overhead.
- Two-stage high-throughput screening. For many PDB inputs, `--refine-top-k N` coarse-fits all inputs first, then runs the expensive local refinement only for the top-N coarse hits.
- GPU acceleration with memory controls. GPU batch size and worker count are capped from current free memory; outer multi-structure parallelism can wait on a memory gate instead of oversubscribing the GPU.

## Discovery ranking

Use the [Discovery environments](../../README.md#reranking-environments-optional) for inference. The [adapter](../../code/search/fit_adapter.py) runs CPU fitting in batches of up to ten representatives, using the original resolution, a zero density threshold, a 2 Å grid, a 45° angular interval and 20 local refinement iterations. Its density CC is the Pearson correlation over voxels with positive simulated density. Out-of-grid fits use the median valid CC for that map. If none are valid, the density term contributes zero and the program warns.

After reranking, `--top1-model` optionally [selects and refines a structure](../../code/search/place.py) within the first class. This step leaves class ranks and the original density CC scores unchanged.

## Installation

```bash
conda create -n cryonet.fit python=3.12 -y
conda activate cryonet.fit

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` installs CUDA 12.1 PyTorch wheels by default. If your CUDA driver requires a different PyTorch build, install the matching `torch` wheel first from the official PyTorch index, then run `python -m pip install -r requirements.txt`.

The old `python misc/perf_mod.py` Biotite patch step is no longer required for normal installs.
CryoNet.Fit now uses an internal Biotite compatibility layer instead of modifying `site-packages`.


## Usage

### Fit One Map Against One Or More Structures

```bash
./run_multi.sh <map_path> <pdb_input> [options]
```

`pdb_input` may be:

- A single `.pdb`, `.cif`, or `.ent` file.
- A directory containing structure files.
- A `.txt` or `.list` file with one structure path per line.
- A comma-separated list such as `"a.pdb,b.pdb,c.pdb"`.

Examples:

```bash
./run_multi.sh map.mrc model.pdb -o fit_out -r 2.0 --force
./run_multi.sh map.mrc pdbs.list -o fit_out -r 2.0 -b 128 -w 10 --local-refine-iters 20 --refine-top-k 10 --force
./run_multi.sh map.mrc pdb_dir -o fit_out -r 3.0 -b 128 -w 10 --local-refine-iters 20 --refine-top-k 10 --force
```

Important options:

```text
-o, --out-dir DIR              Output directory. Default: <map_dir>/fit_multi
-r, --resolution R             Final fitting/scoring resolution. Default: 4.5
-s, --search-resolution R      Global search density resolution. Default: final resolution
-n, --topn N                   Keep top-N candidates per input. Default: 1
-t, --den-thr T                Override map threshold
-v, --voxel-size A             Internal search voxel size in Angstrom. Default: 2.0
-b, --batch-size N             GPU rotation batch size. Default: 64
-w, --workers N                GPU batch worker threads. Default: 1
-j, --fit-workers N            Concurrent structure fits on one GPU
-g, --gpu-id ID                Select physical GPU via CUDA_VISIBLE_DEVICES
--refine-top-k N               Coarse-fit all inputs, then local-refine only top-N by coarse corr
--no-local-refine              Disable local rigid-body refinement
--local-refine-iters N         Local refinement max iterations. Default: 20
--local-refine-rot D           Local rotation bound in degrees. Default: 8.0
--local-refine-shift A         Local shift bound in Angstrom. Default: 16.0
--local-refine-resolution R    Local refinement scoring resolution. Default: final resolution
--force                        Recompute existing outputs
```

### Fit A `/data1/jobs/<jobid>` Directory

```bash
./run_job.sh <jobid> [run_multi.sh options...]
```

`run_job.sh` expects:

```text
/data1/jobs/<jobid>/name.list
/data1/jobs/<jobid>/status
/data1/jobs/<jobid>/<name>.mrc
/data1/jobs/<jobid>/<name>.pdb
```

`name.list` provides the `<name>` values. The final resolution is read from the JSON `resolution` field in `status`.

Example:

```bash
j=test_cryonet.fit
./run_job.sh "$j" --force
```

Outputs are written under:

```text
/data1/jobs/<jobid>/fit_multi/<name>/
```

The main fitted structure is `<name>.pdb`, alternative candidates are saved with score suffixes, and `fit_summary.tsv` records input, output, corr, runtime, and status.

## Parallelism And GPU Memory Safety

There are two levels of parallelism:

- `-w/--workers`: parallel rotation-batch workers inside one fit. This is useful for a single map/PDB pair. The current job default is `-w 4`.
- `-j/--fit-workers`: outer concurrency for multiple PDB inputs. If omitted, the runner chooses a value from current GPU free memory, CPU count, and input count.

For screening tens or hundreds of PDB files, use the two-stage workflow:

```bash
./run_multi.sh map.mrc pdbs.list -o fit_multi -r 3.1 -t 0 -b 128 -w 10 --refine-top-k 10 --force
```

This writes coarse outputs for all inputs and overwrites the selected top-N outputs with locally refined poses. Use `--no-local-refine` for pure coarse screening, or pass `--refine-top-k 0` to locally refine every input.

GPU memory safeguards:

- Rotation batch size and worker count are capped using `torch.cuda.mem_get_info()`.
- Outer fit workers use a GPU memory gate. If free memory is too low, a worker waits instead of starting another fit.
- The default outer fit reserve is 2 GB per fit with 4 GB left free. Override these when embedding inside a larger pipeline.

Environment variables:

```text
CRYONET_FIT_GPU_BATCH_FRACTION   Fraction of free GPU memory usable by rotation batches. Default: 0.3
CRYONET_FIT_GPU_MIN_FREE_GB      Minimum free GPU memory to keep. Default: 2 for batch workers, 4 for outer fit gate
CRYONET_FIT_GPU_FIT_RESERVE_GB   Reserved memory estimate per concurrent fit. Default: 2
CRYONET_FIT_GPU_MEM_POLL_SEC     Wait interval while the fit gate is blocked. Default: 2
CRYONET_FIT_FIT_WORKERS          Outer fit worker count, set by run_multi.sh -j
CRYONET_FIT_MAX_AUTO_FIT_WORKERS Maximum auto-selected outer fit workers. Default: min(16, CPU/4, input_count)
CRYONET_FIT_REFINE_TOP_K         Default value for --refine-top-k. Default: 10
CRYONET_FIT_TRUE_BATCH           Set 0 to disable vectorized batched GPU search. Default: 1
```

## Benchmark Command

On `test_cryonet.fit`, this command preserves ChimeraX-level fitting quality:

```bash
source ../env_312
conda activate cryofold
j=test_cryonet.fit
./run_job.sh "$j" --force
```

Observed result on the current test case:

```text
corr:   0.3376
time:   about 20s internal runtime, about 22s in summary.tsv
```

The uploaded ChimeraX-fit reference scored about `0.337` with the same torch CC scoring path.

For the 100-PDB screening benchmark:

```bash
./run_multi_100.sh
```

Current `run_multi_100.sh` configuration: `-v 2.0 -n 1 -b 128 -w 20 --local-refine-iters 30 --refine-top-k 10 --force`.

Observed on `test_cryonet.fit`: 100/100 successful, best corr `0.4387`, wall time about 7 minutes. The previous all-input local-refine run took about 45 minutes on the same workload.

## Tests

A legacy smoke test is available:

```bash
./tests/refine_v3.sh
```

For the current job-directory workflow, prefer the benchmark command above because it exercises `run_job.sh`, JSON resolution parsing, multi-candidate fitting, local refinement, and summary generation.
