from __future__ import annotations

import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

import torch

pkg_dir = os.path.abspath(str(Path(__file__).parent.parent))
if pkg_dir not in sys.path:
    sys.path.insert(0, pkg_dir)

from cryonet.libs.density.density import DensityInfo
from cryonet.libs.density.fitter import Fitter, threshold_otsu_auto
from cryonet.libs.structure.protein_complex import ProteinComplex


VALID_SUFFIXES = {".pdb", ".cif", ".ent"}


def collect_input_paths(pdb_input: str) -> list[Path]:
    source = Path(pdb_input).expanduser()

    if source.is_dir():
        files = []
        for suffix in sorted(VALID_SUFFIXES):
            files.extend(sorted(source.glob(f"*{suffix}")))
        return files

    if source.is_file():
        if source.suffix.lower() in {".txt", ".list"}:
            base_dir = source.parent
            items = []
            for raw_line in source.read_text().splitlines():
                line = raw_line.split("#", 1)[0].strip()
                if not line:
                    continue
                path = Path(line).expanduser()
                if not path.is_absolute():
                    path = (base_dir / path).resolve()
                items.append(path)
            return items
        return [source.resolve()]

    if "," in pdb_input:
        items = []
        for token in pdb_input.split(","):
            token = token.strip()
            if not token:
                continue
            items.append(Path(token).expanduser().resolve())
        return items

    raise FileNotFoundError(f"PDB input not found: {pdb_input}")


def ensure_valid_inputs(paths: list[Path]) -> list[Path]:
    valid_paths = []
    for path in paths:
        resolved = path.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Input structure not found: {resolved}")
        if resolved.suffix.lower() not in VALID_SUFFIXES:
            raise ValueError(f"Unsupported structure format: {resolved}")
        valid_paths.append(resolved)
    if not valid_paths:
        raise ValueError("No valid input structures found.")
    return valid_paths


def build_output_path(out_dir: Path, input_path: Path, seen_names: dict[str, int]) -> Path:
    if input_path.suffix.lower() == ".pdb":
        filename = input_path.name
    else:
        filename = f"{input_path.stem}.pdb"

    count = seen_names.get(filename, 0)
    seen_names[filename] = count + 1
    if count == 0:
        return out_dir / filename

    stem = Path(filename).stem
    suffix = Path(filename).suffix
    return out_dir / f"{stem}_{count + 1}{suffix}"


def save_alternative_candidates(base_out_path: Path, outputs: list[dict]) -> None:
    if len(outputs) < 2:
        return
    for idx, item in enumerate(outputs):
        alt_path = base_out_path.with_name(
            f"{base_out_path.stem}_{idx}_{item['corr']:.2f}{base_out_path.suffix}"
        )
        item["pc"].to_pdb(str(alt_path))


def fit_one_structure(
    base_map: DensityInfo,
    input_path: Path,
    out_path: Path,
    resolution: float,
    topn: int,
    batch_size: int,
    batch_workers: int,
    den_thr: float | None,
    measure_peak: bool = False,
) -> dict:
    start_time = time.time()
    pc = ProteinComplex.from_file(str(input_path))
    use_gpu = torch.cuda.is_available()
    if use_gpu and measure_peak:
        torch.cuda.reset_peak_memory_stats()
    fitter = Fitter(deepcopy(base_map), str(out_path), pcomplex=pc, res=resolution, topn=topn, t=den_thr)
    fitter.do_batched(batch_size=batch_size, max_workers=batch_workers)
    outputs = fitter.final_list or []
    if not outputs:
        raise RuntimeError(f"No fitting results generated for {input_path}")

    outputs[0]["pc"].to_pdb(str(out_path))
    save_alternative_candidates(out_path, outputs)

    return {
        "input": str(input_path),
        "output": str(out_path),
        "corr": float(outputs[0].get("corr", 0.0)),
        "peak_gb": float(torch.cuda.max_memory_allocated() / 1024**3) if use_gpu and measure_peak else "",
        "seconds": time.time() - start_time,
        "status": "ok",
    }


def write_summary(out_dir: Path, records: list[dict]) -> None:
    summary_path = out_dir / "summary.tsv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["input", "output", "corr", "peak_gb", "seconds", "status"],
            delimiter="\t",
        )
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def detect_fit_workers(peak_gb: float) -> int:
    override = os.environ.get("CRYONET_FIT_FIT_WORKERS")
    if override:
        return max(1, int(override))
    if not torch.cuda.is_available():
        return 1

    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    reserve_gb = float(os.environ.get("CRYONET_FIT_GPU_RESERVE_GB", "2.0"))
    safety = float(os.environ.get("CRYONET_FIT_GPU_SAFETY_FACTOR", "1.6"))
    max_workers = int(os.environ.get("CRYONET_FIT_MAX_FIT_WORKERS", "4"))

    usable_gb = max(total_gb - reserve_gb, 0.0)
    est_gb = max(peak_gb * safety, 0.5)
    workers = max(1, int(usable_gb // est_gb))
    return max(1, min(workers, max_workers))


if __name__ == "__main__":
    if len(sys.argv) < 9:
        raise SystemExit(
            "Usage: python tests/refine_multi.py <map_path> <pdb_input> <out_dir> <resolution> <topn> <batch_size> <batch_workers> <skip_existing> [den_thr]"
        )

    map_path = Path(sys.argv[1]).expanduser().resolve()
    pdb_input = sys.argv[2]
    out_dir = Path(sys.argv[3]).expanduser().resolve()
    resolution = float(sys.argv[4])
    topn = int(sys.argv[5])
    batch_size = int(sys.argv[6])
    batch_workers = int(sys.argv[7])
    skip_existing = bool(int(sys.argv[8]))
    den_thr = float(sys.argv[9]) if len(sys.argv) > 9 else None

    if not map_path.exists():
        raise FileNotFoundError(f"Map file not found: {map_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    input_paths = ensure_valid_inputs(collect_input_paths(pdb_input))

    base_map = DensityInfo(str(map_path), datatype="numpy")
    if den_thr is None:
        den_thr = float(threshold_otsu_auto(base_map.density))
    print(f"using shared thr: {den_thr}")
    print(f"Total input structures: {len(input_paths)}")
    print(f"batched search: batch_size={batch_size}, workers={batch_workers}, skip_existing={skip_existing}")

    seen_names: dict[str, int] = {}
    records = []
    failures = 0
    tasks = []

    for idx, input_path in enumerate(input_paths, start=1):
        out_path = build_output_path(out_dir, input_path, seen_names)
        tasks.append((idx, input_path, out_path))

    pending_tasks = []
    for idx, input_path, out_path in tasks:
        print(f"[{idx}/{len(input_paths)}] fitting {input_path} -> {out_path}")
        if skip_existing and out_path.exists() and out_path.stat().st_size > 0:
            print(f"SKIP existing output: {out_path}")
            records.append(
                {
                    "input": str(input_path),
                    "output": str(out_path),
                    "corr": "",
                    "peak_gb": "",
                    "seconds": "",
                    "status": "skipped_existing",
                    "_idx": idx,
                }
            )
            continue
        pending_tasks.append((idx, input_path, out_path))

    calibration_count = min(len(pending_tasks), int(os.environ.get("CRYONET_FIT_CALIBRATION", "2")))
    peak_gb = 0.0

    def run_task(item, measure_peak=False):
        idx, input_path, out_path = item
        try:
            record = fit_one_structure(
                base_map,
                input_path,
                out_path,
                resolution,
                topn,
                batch_size,
                batch_workers,
                den_thr,
                measure_peak=measure_peak,
            )
        except Exception as exc:
            print(f"FAILED: {input_path}: {exc}", file=sys.stderr)
            return {
                "input": str(input_path),
                "output": str(out_path),
                "corr": "",
                "peak_gb": "",
                "seconds": "",
                "status": f"failed: {exc}",
                "_idx": idx,
            }
        record["_idx"] = idx
        return record

    calibrated = pending_tasks[:calibration_count]
    remaining = pending_tasks[calibration_count:]

    for item in calibrated:
        record = run_task(item, measure_peak=True)
        if str(record.get("status", "")).startswith("failed:"):
            failures += 1
        if record.get("peak_gb"):
            peak_gb = max(peak_gb, float(record["peak_gb"]))
        records.append(record)

    fit_workers = detect_fit_workers(peak_gb) if remaining else 1
    print(f"fit_workers={fit_workers} calibrated_peak_gb={peak_gb:.3f}")

    if fit_workers <= 1 or not remaining:
        for item in remaining:
            record = run_task(item)
            if str(record.get("status", "")).startswith("failed:"):
                failures += 1
            records.append(record)
    else:
        with ThreadPoolExecutor(max_workers=fit_workers) as executor:
            future_map = {executor.submit(run_task, item): item for item in remaining}
            for future in as_completed(future_map):
                record = future.result()
                if str(record.get("status", "")).startswith("failed:"):
                    failures += 1
                records.append(record)

    records.sort(key=lambda item: item.get("_idx", 0))
    for record in records:
        record.pop("_idx", None)

    write_summary(out_dir, records)
    print(f"Summary saved to: {out_dir / 'summary.tsv'}")

    if failures:
        raise SystemExit(failures)
