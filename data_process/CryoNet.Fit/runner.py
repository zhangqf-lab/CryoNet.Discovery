from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import threading
import time
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

import torch


def _resolve_project_dir() -> Path:
    env_root = os.environ.get("CRYONET_SUP_DIR")
    if env_root:
        return Path(env_root).expanduser().resolve() / "cryonet.fit"
    return Path(__file__).resolve().parent


PROJECT_DIR = _resolve_project_dir()
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from cryonet.libs.density.density import DensityInfo  # noqa: E402
from cryonet.libs.density.fastfitter import FastFitter  # noqa: E402
from cryonet.libs.density.fitter import Fitter, threshold_otsu_auto  # noqa: E402
from cryonet.libs.structure.protein_complex import ProteinComplex  # noqa: E402


VALID_SUFFIXES = {".pdb", ".cif", ".ent"}


class GpuMemoryGate:
    def __init__(self, enabled: bool):
        self.enabled = enabled and torch.cuda.is_available()
        self.reserve_bytes = int(float(os.environ.get("CRYONET_FIT_GPU_FIT_RESERVE_GB", "2")) * (1024 ** 3))
        self.min_free_bytes = int(float(os.environ.get("CRYONET_FIT_GPU_MIN_FREE_GB", "4")) * (1024 ** 3))
        self.poll_seconds = float(os.environ.get("CRYONET_FIT_GPU_MEM_POLL_SEC", "2"))
        self._reserved_bytes = 0
        self._condition = threading.Condition()

    def acquire(self):
        if not self.enabled:
            return
        with self._condition:
            while True:
                free_bytes, _ = torch.cuda.mem_get_info()
                available_bytes = free_bytes - self._reserved_bytes
                if available_bytes >= self.reserve_bytes + self.min_free_bytes:
                    self._reserved_bytes += self.reserve_bytes
                    return
                self._condition.wait(timeout=self.poll_seconds)

    def release(self):
        if not self.enabled:
            return
        with self._condition:
            self._reserved_bytes = max(0, self._reserved_bytes - self.reserve_bytes)
            self._condition.notify_all()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.release()
        return False


def choose_fit_workers(input_count: int) -> int:
    if input_count <= 1:
        return 1

    override = os.environ.get("CRYONET_FIT_FIT_WORKERS")
    if override:
        return max(1, min(int(override), input_count))

    if not torch.cuda.is_available():
        cpu_count = os.cpu_count() or 1
        return max(1, min(input_count, max(1, cpu_count // 4)))

    cpu_count = os.cpu_count() or 1
    max_auto_default = max(1, min(16, cpu_count // 4, input_count))
    max_auto_workers = max(1, int(os.environ.get("CRYONET_FIT_MAX_AUTO_FIT_WORKERS", str(max_auto_default))))
    reserve_bytes = int(float(os.environ.get("CRYONET_FIT_GPU_FIT_RESERVE_GB", "2")) * (1024 ** 3))
    min_free_bytes = int(float(os.environ.get("CRYONET_FIT_GPU_MIN_FREE_GB", "4")) * (1024 ** 3))

    try:
        free_bytes, _ = torch.cuda.mem_get_info()
    except Exception:
        return 1

    mem_workers = max(1, (free_bytes - min_free_bytes) // max(reserve_bytes, 1))
    return max(1, min(input_count, max_auto_workers, int(mem_workers)))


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
            if token:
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
    eval_map: DensityInfo,
    input_path: Path,
    out_path: Path,
    resolution: float,
    topn: int,
    batch_size: int,
    batch_workers: int,
    voxel_size: float,
    search_resolution: float | None,
    ang_interval: float,
    local_refine: bool,
    local_refine_resolution: float | None,
    local_refine_maxiter: int,
    local_refine_rot: float,
    local_refine_shift: float,
    den_thr: float | None,
    gpu_gate: GpuMemoryGate | None = None,
) -> dict:
    start_time = time.time()
    pc = ProteinComplex.from_file(str(input_path))
    use_gpu = torch.cuda.is_available()
    gate_context = gpu_gate if use_gpu and gpu_gate is not None else nullcontext()
    with gate_context:
        fitter_cls = FastFitter if use_gpu and os.environ.get("CRYONET_FIT_FAST_FITTER", "1") != "0" else Fitter
        fitter = fitter_cls(
            base_map,
            str(out_path),
            pcomplex=pc,
            eval_den=eval_map,
            res=resolution,
            search_res=search_resolution,
            ang_interval=ang_interval,
            topn=topn,
            t=den_thr,
            voxel_size=voxel_size,
            gpu=use_gpu,
            num_workers=batch_workers,
            local_refine=local_refine,
            local_refine_res=local_refine_resolution,
            local_refine_maxiter=local_refine_maxiter,
            local_refine_rot=local_refine_rot,
            local_refine_shift=local_refine_shift,
        )
        if use_gpu:
            fitter.do_batched(batch_size=batch_size, max_workers=batch_workers)
        else:
            fitter.do()

        outputs = fitter.final_list or []
        if not outputs:
            raise RuntimeError(f"No fitting results generated for {input_path}")

        outputs[0]["pc"].to_pdb(str(out_path))
        save_alternative_candidates(out_path, outputs)

        return {
            "input": str(input_path),
            "output": str(out_path),
            "corr": float(outputs[0].get("corr", 0.0)),
            "seconds": time.time() - start_time,
            "status": "ok",
        }


def write_summary(out_dir: Path, records: list[dict]) -> None:
    summary_path = out_dir / "fit_summary.tsv"
    tmp_path = summary_path.with_name(f".{summary_path.name}.{os.getpid()}.{threading.get_ident()}.part")
    with tmp_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["input", "output", "corr", "seconds", "status"], delimiter="\t")
        writer.writeheader()
        for record in records:
            writer.writerow(record)
    tmp_path.replace(summary_path)


def run_single(args) -> int:
    map_path = args.map_path.expanduser().resolve()
    input_path = ensure_valid_inputs([args.input_path.expanduser().resolve()])[0]
    output_path = args.output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    base_map = DensityInfo(str(map_path), datatype="numpy")
    den_thr = args.den_thr
    if den_thr is None:
        den_thr = float(threshold_otsu_auto(base_map.density))
    eval_map = deepcopy(base_map)
    eval_map.to_torch()

    record = fit_one_structure(
        base_map,
        eval_map,
        input_path,
        output_path,
        args.resolution,
        args.topn,
        args.batch_size,
        args.batch_workers,
        args.voxel_size,
        args.search_resolution,
        args.ang_interval,
        not args.no_local_refine,
        args.local_refine_resolution,
        args.local_refine_maxiter,
        args.local_refine_rot,
        args.local_refine_shift,
        den_thr,
    )
    print(f"fit complete: {record['output']} corr={record['corr']:.4f} seconds={record['seconds']:.2f}")
    return 0


def run_multi(args) -> int:
    map_path = args.map_path.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    input_paths = ensure_valid_inputs(collect_input_paths(args.pdb_input))
    base_map = DensityInfo(str(map_path), datatype="numpy")
    den_thr = args.den_thr
    if den_thr is None:
        den_thr = float(threshold_otsu_auto(base_map.density))
    eval_map = deepcopy(base_map)
    eval_map.to_torch()

    print(f"using shared thr: {den_thr}")
    print(f"Total input structures: {len(input_paths)}")
    print(
        "batched search:"
        f" batch_size={args.batch_size}, workers={args.batch_workers}, skip_existing={int(not args.force)}"
    )

    seen_names: dict[str, int] = {}
    records_by_index: dict[int, dict] = {}
    tasks = []
    failures = 0
    fit_workers = choose_fit_workers(len(input_paths))
    batch_workers_per_fit = args.batch_workers
    if fit_workers > 1 and args.batch_workers > 1:
        batch_workers_per_fit = max(1, math.ceil(args.batch_workers / fit_workers))
    gpu_gate = GpuMemoryGate(enabled=(fit_workers > 1 and torch.cuda.is_available()))
    if fit_workers > 1:
        print(
            "fit concurrency:"
            f" workers={fit_workers}, gpu_mem_gate={int(gpu_gate.enabled)},"
            f" reserve_gb={gpu_gate.reserve_bytes / (1024 ** 3):.1f},"
            f" min_free_gb={gpu_gate.min_free_bytes / (1024 ** 3):.1f},"
            f" batch_workers_per_fit={batch_workers_per_fit}"
        )

    for idx, input_path in enumerate(input_paths, start=1):
        out_path = build_output_path(out_dir, input_path, seen_names)
        print(f"[{idx}/{len(input_paths)}] fitting {input_path} -> {out_path}")

        if not args.force and out_path.exists() and out_path.stat().st_size > 0:
            print(f"SKIP existing output: {out_path}")
            records_by_index[idx] = {
                "input": str(input_path),
                "output": str(out_path),
                "corr": "",
                "seconds": "",
                "status": "skipped_existing",
            }
            continue

        tasks.append((idx, input_path, out_path))

    def run_task(task, *, local_refine_enabled: bool):
        idx, input_path, out_path = task
        try:
            record = fit_one_structure(
                base_map,
                eval_map,
                input_path,
                out_path,
                args.resolution,
                args.topn,
                args.batch_size,
                batch_workers_per_fit,
                args.voxel_size,
                args.search_resolution,
                args.ang_interval,
                local_refine_enabled,
                args.local_refine_resolution,
                args.local_refine_maxiter,
                args.local_refine_rot,
                args.local_refine_shift,
                den_thr,
                gpu_gate=gpu_gate,
            )
        except Exception as exc:
            import traceback
            print(f"FAILED: {input_path}: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            record = {
                "input": str(input_path),
                "output": str(out_path),
                "corr": "",
                "seconds": "",
                "status": f"failed: {exc}",
            }
        return idx, record

    def run_task_group(task_group, *, local_refine_enabled: bool):
        group_records = {}
        def record_and_flush(idx, record):
            group_records[idx] = record
            records_by_index[idx] = record
            partial_records = [records_by_index[key] for key in sorted(records_by_index)]
            write_summary(out_dir, partial_records)

        if fit_workers <= 1 or len(task_group) <= 1:
            for task in task_group:
                idx, record = run_task(task, local_refine_enabled=local_refine_enabled)
                record_and_flush(idx, record)
        else:
            with ThreadPoolExecutor(max_workers=min(fit_workers, len(task_group))) as executor:
                futures = [
                    executor.submit(run_task, task, local_refine_enabled=local_refine_enabled)
                    for task in task_group
                ]
                for future in as_completed(futures):
                    idx, record = future.result()
                    record_and_flush(idx, record)
        return group_records

    refine_top_k = max(0, int(args.refine_top_k or 0))
    if refine_top_k > 0 and not args.no_local_refine and len(tasks) > refine_top_k:
        print(f"two-stage refine: coarse_search=all, local_refine_top_k={refine_top_k}")
        coarse_records = run_task_group(tasks, local_refine_enabled=False)
        records_by_index.update(coarse_records)

        ok_records = []
        for task in tasks:
            idx = task[0]
            record = coarse_records.get(idx, {})
            if record.get("status") != "ok" or record.get("corr") in {"", None}:
                continue
            try:
                ok_records.append((float(record["corr"]), task))
            except (TypeError, ValueError):
                continue

        refine_tasks = [task for _, task in sorted(ok_records, key=lambda item: item[0], reverse=True)[:refine_top_k]]
        if refine_tasks:
            print(
                "local refine selected:"
                f" {len(refine_tasks)}/{len(tasks)} by coarse corr"
            )
            refined_records = run_task_group(refine_tasks, local_refine_enabled=True)
            records_by_index.update(refined_records)
    else:
        records_by_index.update(
            run_task_group(tasks, local_refine_enabled=(not args.no_local_refine))
        )

    failures = sum(
        1 for record in records_by_index.values()
        if str(record.get("status", "")).startswith("failed:")
    )

    records = [records_by_index[idx] for idx in sorted(records_by_index)]
    write_summary(out_dir, records)
    print(f"Summary saved to: {out_dir / 'fit_summary.tsv'}")
    return failures


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fast batched entrypoint for cryonet.fit. Search scoring uses built-in V vector-product scoring.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common_flags(subparser):
        subparser.add_argument(
            "--resolution",
            type=float,
            default=4.5,
            help="Fit resolution in Angstrom. Default: %(default)s.",
        )
        subparser.add_argument(
            "--topn",
            type=int,
            default=1,
            help="Keep top-N candidates per input. Default: %(default)s.",
        )
        subparser.add_argument(
            "--den-thr",
            type=float,
            default=None,
            help="Override density threshold. If omitted, compute one shared Otsu threshold from the target map.",
        )
        subparser.add_argument(
            "--voxel-size",
            type=float,
            default=2.0,
            help="Internal search voxel size in Angstrom. Default: %(default)s.",
        )
        subparser.add_argument(
            "--search-resolution",
            type=float,
            default=None,
            help="Global search resolution. If omitted, use the fit resolution.",
        )
        subparser.add_argument(
            "--ang-interval",
            type=float,
            default=float(os.environ.get("CRYONET_FIT_ANG_INTERVAL", "15")),
            help="Global Euler angle search interval in degrees. Default: %(default)s.",
        )
        subparser.add_argument(
            "--no-local-refine",
            action="store_true",
            help="Disable local rigid-body refinement.",
        )
        subparser.add_argument(
            "--local-refine-resolution",
            type=float,
            default=None,
            help="Local refinement scoring resolution. If omitted, use the fit resolution.",
        )
        subparser.add_argument(
            "--local-refine-maxiter",
            type=int,
            default=20,
            help="Local refinement max iterations. run_multi.sh exposes this as --local-refine-iters. Default: %(default)s.",
        )
        subparser.add_argument(
            "--local-refine-rot",
            type=float,
            default=8.0,
            help="Local refinement rotation bound in degrees. Default: %(default)s.",
        )
        subparser.add_argument(
            "--local-refine-shift",
            type=float,
            default=16.0,
            help="Local refinement shift bound in Angstrom. Default: %(default)s.",
        )
        subparser.add_argument(
            "--refine-top-k",
            type=int,
            default=int(os.environ.get("CRYONET_FIT_REFINE_TOP_K", "10")),
            help=(
                "For multi-input runs, coarse-fit all inputs and local-refine only the top K by coarse corr. "
                "Default: %(default)s."
            ),
        )
        subparser.add_argument(
            "--batch-size",
            type=int,
            default=int(os.environ.get("CRYONET_FIT_BATCH_SIZE", "64")),
            help="GPU batched search size. Default: %(default)s.",
        )
        subparser.add_argument(
            "--batch-workers",
            type=int,
            default=int(os.environ.get("CRYONET_FIT_BATCH_WORKERS", "10")),
            help="GPU batched worker threads. Default: %(default)s.",
        )

    single = subparsers.add_parser(
        "single",
        help="Fit one structure into one target map.",
        description="Fit one structure into one target map. Search scoring uses built-in V vector-product scoring.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    single.add_argument("map_path", type=Path, help="Target map file (.mrc/.map/.ccp4).")
    single.add_argument("input_path", type=Path, help="Input structure file (.pdb/.cif/.ent).")
    single.add_argument("output_path", type=Path, help="Output PDB path.")
    add_common_flags(single)

    multi = subparsers.add_parser(
        "multi",
        help="Fit one or more structures into one target map.",
        description=(
            "Fit one or more structures into one target map.\n"
            "Search scoring uses built-in V vector-product scoring.\n\n"
            "run_multi.sh-only wrappers:\n"
            "  -o/--out-dir maps to the positional out_dir below.\n"
            "  -j/--fit-workers sets CRYONET_FIT_FIT_WORKERS before invoking runner.py.\n"
            "  -g/--gpu-id sets CUDA_VISIBLE_DEVICES before invoking runner.py."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    multi.add_argument("map_path", type=Path, help="Target map file (.mrc/.map/.ccp4).")
    multi.add_argument(
        "pdb_input",
        help=(
            "Input structures: a single PDB/CIF file, a directory containing PDB/CIF files,\n"
            "a .txt/.list file with one path per line, or comma-separated structure paths."
        ),
    )
    multi.add_argument("out_dir", type=Path, help="Output directory.")
    add_common_flags(multi)
    multi.add_argument(
        "--force",
        action="store_true",
        help="Recompute outputs even if target files already exist.",
    )

    return parser.parse_args()


def main() -> int:
    if not PROJECT_DIR.is_dir():
        raise FileNotFoundError(f"CryoNet.fit directory not found: {PROJECT_DIR}")

    args = parse_args()
    if args.command == "single":
        return run_single(args)
    if args.command == "multi":
        return run_multi(args)
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
