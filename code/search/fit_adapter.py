"""Compute the Discovery ranking feature using the bundled CPU CryoNet.Fit."""
import csv
import math
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


RUNNER = Path(__file__).resolve().parents[2] / "data_process" / "CryoNet.Fit" / "runner.py"
GRID_FAILURE = "failed: Gaussian density lookup outside the reference grid"


def _cpu_env():
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("CRYONET_FIT_") and k not in ("PYTHONPATH", "CRYONET_SUP_DIR")}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMBA_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CRYONET_FIT_FIT_WORKERS="1",
               CRYONET_FIT_DISCOVERY="1")
    return env


def _available_cores():
    """Prefer one logical CPU per physical core within the current allocation."""
    if not hasattr(os, "sched_getaffinity") or not shutil.which("taskset"):
        return []
    cpus = sorted(os.sched_getaffinity(0))
    physical = {}
    for cpu in cpus:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            key = tuple((topology / name).read_text().strip()
                        for name in ("physical_package_id", "core_id"))
        except OSError:
            return cpus
        physical.setdefault(key, cpu)
    return list(physical.values())


def _fit_batch(python, map_path, paths, resolution, env, *, pose_output=None, cpu=None):
    with tempfile.TemporaryDirectory(prefix="discovery-fit-") as folder:
        root = Path(folder)
        inputs = root / "structures.list"
        inputs.write_text("".join(str(p) + "\n" for p in paths))
        # Fit normally refines only the best ten poses across a batch. Keeping
        # every batch within this limit gives every representative local refinement.
        cmd = [
            python, str(RUNNER), "multi", str(map_path), str(inputs), str(root),
            "--resolution", str(resolution), "--den-thr", "0", "--ang-interval", "45",
            "--voxel-size", "2", "--topn", "1", "--batch-workers", "2",
            "--local-refine-maxiter", "20", "--local-refine-rot", "8",
            "--local-refine-shift", "16", "--refine-top-k", "10", "--force",
        ]
        if cpu is not None:
            cmd = ["taskset", "-c", str(cpu), *cmd]
        run = subprocess.run(cmd, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        summary = root / "fit_summary.tsv"
        if not summary.is_file():
            raise RuntimeError(f"CryoNet.Fit exited with {run.returncode} without a summary.\n{run.stdout[-3000:]}")
        with summary.open(newline="") as handle:
            records = list(csv.DictReader(handle, delimiter="\t"))
        if [Path(r["input"]) for r in records] != paths:
            raise RuntimeError(f"Incomplete or misordered fit summary.\n{run.stdout[-3000:]}")
        scores = []
        for row in records:
            if pose_output is None and row["status"] == GRID_FAILURE and not row["corr"]:
                warnings.warn(f"{row['input']} {row['status']}. Using a missing density CC.")
                scores.append(None)
                continue
            if row["status"] != "ok":
                raise RuntimeError(f"{row['input']} {row['status']}\n{run.stdout[-3000:]}")
            cc = float(row["corr"])
            if not math.isfinite(cc) or abs(cc) > 1.000001:
                raise ValueError(f"Invalid density CC for {row['input']}: {cc}")
            scores.append(cc)
        if run.returncode != scores.count(None):
            raise RuntimeError(f"Unexpected CryoNet.Fit exit code {run.returncode}.\n{run.stdout[-3000:]}")
        if pose_output is not None:
            row, = records
            with pose_output.open("xb") as handle:
                handle.write(Path(row["output"]).read_bytes())
        return scores


def fit_pose(map_path, pdb_path, resolution, output):
    """Place one already selected structure. This pose never enters ranking."""
    env = _cpu_env()
    env["CRYONET_FIT_DISCOVERY_POSE"] = "1"
    path = Path(pdb_path).resolve(strict=True)
    _fit_batch(sys.executable, map_path, [path], resolution, env, pose_output=output)


def fit_candidates(map_path, pdb_paths, resolution, *, python=None, workers=1):
    """Return one raw density CC per input, in order. Missing scores are None.

    Run this after selecting one representative per class. The caller imputes
    missing values across the entire query, never within an individual batch.
    """
    target = Path(map_path).expanduser().resolve(strict=True)
    paths = [Path(p).expanduser().resolve(strict=True) for p in pdb_paths]
    if not target.is_file() or not paths:
        raise ValueError("Expected a map file and at least one representative")
    if not math.isfinite(resolution) or resolution <= 0 or not 1 <= workers <= 10:
        raise ValueError("Expected a positive map resolution and 1 to 10 Fit workers")
    for p in paths:
        if not p.is_file() or any(ch in str(p) for ch in "#\r\n"):
            raise ValueError(f"Invalid structure list entry: {p}")
    env = _cpu_env()

    # Keep each ranking batch identical when the available core count changes.
    # Each process gets every tenth representative and its own physical core.
    if len(paths) > 100:
        raise ValueError("The Discovery model accepts up to 100 representatives")
    cpus = _available_cores()
    count = min(workers, len(paths), len(cpus) or workers)

    def run_worker(worker):
        cpu = cpus[worker] if cpus else None
        for start in range(worker, min(10, len(paths)), count):
            scores[start::10] = _fit_batch(
                python or sys.executable, target, paths[start::10], resolution, env, cpu=cpu
            )

    scores = [None] * len(paths)
    with ThreadPoolExecutor(max_workers=count) as executor:
        list(executor.map(run_worker, range(count)))
    return scores
