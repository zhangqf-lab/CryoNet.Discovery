# fit100 parameter sweep

This folder keeps the scripts used for the 100-structure parameter sweep based on `run_multi_100.sh`.

Grid:

- scoring: built-in V mode only
- density threshold: omitted/auto (`none`) and `-t 0`
- `-w`: `10 20 30`
- `--local-refine-iters`: `10 20 30`

Default fixed parameters:

- map: `/data1/jobs/test_cryonet.fit/48116_B.map`
- PDB list: parsed from `run_multi_100.sh`
- `-r 3.1 -v 2.0 -n 1 -b 128 --refine-top-k 10 --force`

Recommended run command:

```bash
cd /home/jsptgpu/exp/cryonet_sup_dev/cryonet.fit
SWEEP_CPUS=80 bash tests/fit100_sweep_4gpu.sh fit100_grid_20260429_c80
```

By default, results are written to `/data1/jobs/test_cryonet.fit/<run_id>`.
The 4-GPU script resumes safely: combinations with an existing non-empty `summary.tsv` are skipped.
Use `SWEEP_CPUS=90` to test a 90-CPU allocation instead of the default 80 CPUs.

Collect or refresh the report:

```bash
bash tests/fit100_collect_results.sh /data1/jobs/test_cryonet.fit/fit100_grid_20260429_c80
```

Reports:

- `results_corrected.tsv`
- `top_results_corrected.tsv`

The `*_corrected.tsv` parser strips CRLF from `summary.tsv` status values before counting `ok` and selecting the best `corr`.
