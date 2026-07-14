#!/usr/bin/env python3
"""CryoNet.Fit command line entrypoint for web-server jobs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_SUFFIXES = {".pdb", ".cif"}
MAP_SUFFIXES = {".mrc", ".map", ".ccp4"}


def _json_default(obj):
    try:
        import numpy as np

        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _load_json(path: Path) -> dict:
    if path.exists() and path.stat().st_size > 0:
        with path.open() as fh:
            return json.load(fh)
    return {}


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as fh:
        json.dump(payload, fh, indent=4, default=_json_default)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def _update_status(status_path: Path, updates: dict) -> dict:
    data = _load_json(status_path)
    data.update(updates)
    _write_json(status_path, data)
    return data


def _validate_suffix(path: Path, allowed: set[str], label: str) -> None:
    if path.suffix.lower() not in allowed:
        allowed_text = "/".join(sorted(allowed))
        raise ValueError(f"{label} must end with one of: {allowed_text}")


def _resolution_warning(resolution: float) -> str:
    if resolution <= 0:
        return "Resolution is less than or equal to 0. Please check whether the input is wrong."
    if resolution < 1:
        return "The resolution is very high (< 1 Angstrom). Please confirm the input is correct."
    if resolution > 10:
        return "The resolution is very low (> 10 Angstrom). Please confirm the input is correct."
    return ""


def _safe_basename(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name.strip())
    return cleaned.strip("._-") or "query"


def _copy_input(src: Path, out_dir: Path, name: str | None = None) -> Path:
    src = src.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / (name or src.name)
    if src != dst:
        shutil.copy2(src, dst)
    return dst


def _relative_to_server_root(path: Path) -> str:
    path = path.resolve()
    server_root = Path("/data/cryoserver/server").resolve()
    jobs_root = Path("/data1/jobs").resolve()
    try:
        return str(path.relative_to(server_root))
    except ValueError:
        pass
    try:
        return str(Path("data/jobs") / path.relative_to(jobs_root))
    except ValueError:
        return str(path)


def _read_summary(summary_path: Path) -> dict:
    if not summary_path.exists() or summary_path.stat().st_size == 0:
        return {}
    with summary_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        return {}
    row = rows[0]
    for key in ("corr", "seconds"):
        value = row.get(key)
        if value not in {"", None}:
            try:
                row[key] = float(value)
            except ValueError:
                pass
    return row


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CryoNet.Fit rigid-body fitting.")
    parser.add_argument("model_path", type=Path, help="Atomic model file (.pdb/.cif)")
    parser.add_argument("map_path", type=Path, help="Cryo-EM map file (.mrc/.map/.ccp4)")
    parser.add_argument("resolution", type=float, help="Map resolution in Angstrom")
    parser.add_argument("out_dir", type=Path, help="Output directory")
    parser.add_argument("--name", type=str, default="", help="Optional output basename")
    parser.add_argument("--status_path", type=Path, default=None, help="Status JSON path")
    parser.add_argument("--topn", type=int, default=1, help="Number of candidates to keep")
    parser.add_argument("--batch_size", type=int, default=64, help="GPU batched search size")
    parser.add_argument("--batch_workers", type=int, default=4, help="GPU batched worker threads")
    parser.add_argument("--voxel_size", type=float, default=2.0, help="Internal search voxel size")
    parser.add_argument("--ang_interval", type=float, default=None, help="Global Euler angle search interval")
    parser.add_argument("--local_refine_iters", type=int, default=20, help="Local refinement iterations")
    parser.add_argument("--no_local_refine", action="store_true", help="Disable local rigid-body refinement")
    parser.add_argument("--force", action="store_true", help="Recompute even when fitting output exists")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_path = args.model_path.expanduser()
    map_path = args.map_path.expanduser()
    out_dir = args.out_dir.expanduser().resolve()
    status_path = (args.status_path.expanduser().resolve() if args.status_path else out_dir / "status")

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not map_path.exists():
        raise FileNotFoundError(f"Map file not found: {map_path}")
    _validate_suffix(model_path, MODEL_SUFFIXES, "Model file")
    _validate_suffix(map_path, MAP_SUFFIXES, "Map file")

    warning = _resolution_warning(float(args.resolution))
    if float(args.resolution) <= 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        _update_status(
            status_path,
            {
                "msg": warning,
                "progress": 0,
                "stg": 7,
                "error_code": 1,
                "resolution": float(args.resolution),
                "resolution_warning": warning,
                "updated_at": int(time.time()),
            },
        )
        raise ValueError("Resolution must be greater than 0.")

    basename = _safe_basename(args.name or model_path.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    local_model = _copy_input(model_path, out_dir, f"{basename}{model_path.suffix.lower()}")
    local_map = _copy_input(map_path, out_dir, f"{basename}{map_path.suffix.lower()}")
    fit_dir = out_dir / "fit_multi" / basename
    final_model = out_dir / f"{basename}_CryoNet.Fit.pdb"
    vcx_dir = out_dir / "vcx"

    _update_status(
        status_path,
        {
            "msg": "Running rigid-body fitting.",
            "progress": 20,
            "resolution": float(args.resolution),
            "mapname": basename,
            "input_model": _relative_to_server_root(local_model),
            "mapfile": _relative_to_server_root(local_map),
            "resolution_warning": warning,
            "updated_at": int(time.time()),
        },
    )

    runner_path = PROJECT_DIR / "runner.py"
    if not runner_path.exists():
        raise FileNotFoundError(f"CryoNet.Fit runner not found: {runner_path}")

    cmd = [
        sys.executable,
        str(runner_path),
        "multi",
        str(local_map),
        str(local_model),
        str(fit_dir),
        "--resolution",
        f"{float(args.resolution):g}",
        "--topn",
        str(args.topn),
        "--voxel-size",
        str(args.voxel_size),
        "--batch-size",
        str(args.batch_size),
        "--batch-workers",
        str(args.batch_workers),
        "--local-refine-maxiter",
        str(args.local_refine_iters),
    ]
    if args.ang_interval is not None:
        cmd.extend(["--ang-interval", str(args.ang_interval)])
    if args.no_local_refine:
        cmd.append("--no-local-refine")
    if args.force:
        cmd.append("--force")

    try:
        subprocess.run(cmd, cwd=PROJECT_DIR, check=True)

        summary_path = fit_dir / "summary.tsv"
        summary = _read_summary(summary_path)
        fitted_path = Path(summary.get("output") or fit_dir / f"{basename}.pdb")
        if not fitted_path.exists():
            candidates = sorted(fit_dir.glob("*.pdb"))
            if not candidates:
                raise RuntimeError(f"CryoNet.Fit did not produce a fitted PDB in: {fit_dir}")
            fitted_path = candidates[0]

        shutil.copy2(fitted_path, final_model)
        vcx_dir.mkdir(parents=True, exist_ok=True)
        vcx_model = vcx_dir / final_model.name
        shutil.copy2(final_model, vcx_model)
        fit_summary = vcx_dir / "summary.tsv"
        if summary_path.exists():
            shutil.copy2(summary_path, fit_summary)
        else:
            fit_summary.write_text("input\toutput\tcorr\tseconds\tstatus\n", encoding="utf-8")

        updates = {
            "msg": "Complete.",
            "progress": 100,
            "stg": 5,
            "error_code": 0,
            "pdb": {
                "pd": _relative_to_server_root(final_model),
                "input": _relative_to_server_root(local_model),
                "vcx": _relative_to_server_root(vcx_model),
            },
            "mapfile": _relative_to_server_root(local_map),
            "fitfile": _relative_to_server_root(final_model),
            "fitdir": _relative_to_server_root(vcx_dir),
            "fit_summary": _relative_to_server_root(fit_summary),
            "valfile": _relative_to_server_root(fit_summary),
            "updated_at": int(time.time()),
        }
        if summary:
            updates["fit"] = summary
            if summary.get("corr") not in {"", None}:
                updates["fit_corr"] = summary["corr"]
        if warning:
            updates["resolution_warning"] = warning

        _update_status(status_path, updates)
    except Exception as exc:
        _update_status(
            status_path,
            {
                "msg": f"Fitting failed: {exc}",
                "progress": 80,
                "stg": 7,
                "error_code": 1,
                "updated_at": int(time.time()),
            },
        )
        raise

    print(f"CryoNet.Fit fitting complete: {final_model}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
