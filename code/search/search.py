"""Retrieve structures and optionally rerank the first 100 distinct classes."""
import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

from features import select_candidates

ROOT = Path(__file__).resolve().parents[2]
DATABASES = ("cath", "scope", "cath_benchmark", "scope_benchmark")


def load_database(name, ckpt):
    """Read a trusted DateDB release. Preserve embedding order for distance ties."""
    dataset = name.split("_")[0]
    gallery = "bench" if name.endswith("_benchmark") else "full"
    metadata = ROOT / "data_list" / f"{dataset}_DateDB_{gallery}.txt"
    details = {}
    for row in metadata.read_text().splitlines():
        _, key, label, region = row.split()
        if key in details or Path(key).name != key:
            raise ValueError(f"Invalid or duplicate structure ID {key} in {metadata}")
        details[key] = (label, region)

    def read(field):
        path = ckpt / name / f"{name}_DateDB_{field}.txt"
        if name == "scope" and field == "list_modelid" and not path.exists():
            path = path.with_name("scope_DateDB_listl_modelid.txt")
        with path.open("rb") as stream:
            return pickle.load(stream)

    ids = read("list_modelid")
    labels = read("dic_modelid_label")
    if len(ids) != len(details) or set(ids) != set(details):
        raise ValueError(f"DateDB IDs do not match {metadata}")
    if any(labels[key] != details[key][0] for key in ids):
        raise ValueError(f"DateDB classes do not match {metadata}")
    vectors = np.asarray(read("list_modelembedding"), dtype=np.float32)
    if vectors.shape != (len(ids), 128) or not np.isfinite(vectors).all():
        raise ValueError("Invalid DateDB embeddings")
    return vectors, ids, [labels[key] for key in ids], details


def retrieve(query, vectors, ids, labels):
    # The reference reranker uses these exact float32 reductions for both
    # representative selection and log-distance features. Keep DateDB tie order.
    query = np.asarray(query, dtype=np.float32)
    if query.shape != (128,) or not np.isfinite(query).all():
        raise ValueError("Expected a finite 128-component query embedding")
    distances = np.square(vectors - query).sum(axis=1)
    return select_candidates(distances, ids, labels)


def query_resolution(dataset, query_id, data_dir=ROOT / "data_list"):
    """Use map identity and resolution only. Never read a target label for scoring."""
    for prefix in ("intermediatetohigh", "low"):
        path = data_dir / f"{prefix}_{dataset}_bench.txt"
        for row in path.read_text().splitlines():
            _, domain, _, _, emdb, resolution = row.split()
            if emdb + "_" + domain.split("_", 1)[1] == query_id:
                return float(resolution)
    raise ValueError(f"Unknown {dataset} benchmark query {query_id!r}")


def check_map(path, dataset, query_id, data_dir=ROOT / "data_list"):
    """Catch ID mix-ups while allowing locally regenerated segment files."""
    expected = f"{dataset}_map/emd_5r_chimera_{query_id}.map"
    manifest = data_dir / "benchmark_maps.sha256"
    hashes = {name: digest for digest, name in
              (line.split() for line in manifest.read_text().splitlines())}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    checksum = digest.hexdigest()
    if expected not in hashes:
        raise ValueError(f"No checksum for {expected} in {manifest}")
    if hashes[expected] != checksum:
        if checksum in hashes.values():
            raise ValueError(f"{path} belongs to a different benchmark query")
        warnings.warn(f"{path} differs from the archived {expected}. "
                      "Verify segmentation, resolution and map ID before comparing ranks.")


def cpu_environment():
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[name] = "1"
    env.update(PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="")
    # These settings can point to the tower's Python packages or CUDA libraries.
    for name in ("PYTHONPATH", "LD_PRELOAD"):
        env.pop(name, None)
    return env


def rerank(args, pool, map_path, resolution, held_out):
    paths = [args.pdb_dir / (c["candidate"] + ".pdb") for c in pool]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} representative structures under {args.pdb_dir}, "
            f"including {missing[0].name}. Prepare the domain PDBs or check --pdb-dir."
        )
    job = dict(map=str(map_path), pool=pool, pdb_dir=str(args.pdb_dir.resolve()),
               resolution=resolution, held_out=held_out, workers=args.workers,
               fit_python=args.fit_python)
    with tempfile.TemporaryDirectory(prefix="discovery-") as directory:
        request = Path(directory) / "request.json"
        request.write_text(json.dumps(job, allow_nan=False))
        script = Path(__file__).with_name("rerank.py")
        subprocess.run([args.feature_python, str(script), str(request)],
                       check=True, env=cpu_environment())
        return json.loads(request.with_name("rank.json").read_text())


def write_results(output, stem, ids, labels, details, order, classes, pool, result):
    """Write network structure ranks, final class ranks and fitted representatives."""
    members = defaultdict(list)
    for i in order:
        members[labels[i]].append(ids[i])
    if result is not None:
        indices = result["order"]
        if sorted(indices) != list(range(len(pool))):
            raise ValueError("Invalid output permutation")
        classes = [pool[i]["label"] for i in indices] + classes[len(indices):]
    output.mkdir(exist_ok=True, parents=True)

    def save(suffix, header, rows):
        path = output / (stem + suffix)
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
        print(path)

    # Keep the released column spellings for existing TSV readers.
    header = ["Rank", "Structrue ID", "Domain ID", "Detail information"]
    # Move representatives among their original structure slots. Other members
    # stay in place. Preserve the network order in the first column.
    new_ranks = {}
    if result is not None:
        header.append("Reranked structure rank")
        slots = [c["structure_rank"] for c in pool]
        new_ranks = {slots[i]: slot for slot, i in zip(slots, indices)}

    def structure_rows():
        for rank, i in enumerate(order, 1):
            row = [rank, ids[i], labels[i], details[ids[i]][1]]
            if result is not None:
                row.append(new_ranks.get(rank, rank))
            yield row

    save("_result.tsv", header, structure_rows())
    if result is not None:
        save("_reranked.tsv",
             ["Rank", "Domain ID", "Representative", "Network class rank",
              "Network structure rank", "Density CC", "Score"],
             ((rank, pool[i]["label"], pool[i]["candidate"], i + 1,
               pool[i]["structure_rank"], result["cc"][i], result["scores"][i])
              for rank, i in enumerate(indices, 1)))
    save("_result_uniq.tsv", ["Rank", "Structrue IDs", "Domain ID"],
         ((rank, ",".join(members[label]), label) for rank, label in enumerate(classes, 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("filename")
    parser.add_argument("database", choices=DATABASES, type=str.lower)
    parser.add_argument("--query-id", help="Archived query, e.g. 7546_D_1. Uses held-out weights.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resolution", type=float, help="Map resolution in Å. Use alone for new maps.")
    mode.add_argument("--data-dir", type=Path, help="External query lists and checksums for --query-id")
    mode.add_argument("--retrieval-only", action="store_true", help="Skip fitting and reranking.")
    parser.add_argument("--top1-model", action="store_true",
                        help="After reranking, select and refine a member of the first class.")
    parser.add_argument("--pdb-dir", type=Path, help="Directory containing representative domain PDBs")
    parser.add_argument("--ckpt", type=Path, default=ROOT / "ckpt")
    parser.add_argument("--output", type=Path, help="Results directory")
    parser.add_argument("--device", default="auto", help="DensityTower only: cpu, cuda, cuda:N, auto")
    parser.add_argument("--threads", type=int, help="DensityTower CPU threads")
    parser.add_argument("--workers", type=int, default=4, help="CPU concurrency for reranking (1–10)")
    parser.add_argument("--feature-python", default=os.getenv("DISCOVERY_FEATURE_PYTHON"))
    parser.add_argument("--fit-python", default=os.getenv("DISCOVERY_FIT_PYTHON"))
    args = parser.parse_args()
    source = (args.directory / args.filename).absolute()
    if not source.is_file():
        parser.error(f"Map not found: {source}")
    benchmark = args.database.endswith("_benchmark")
    if args.output is None:
        args.output = ROOT / "results"
        if benchmark or args.resolution is not None:
            args.output /= args.database
            if args.retrieval_only:
                args.output /= "retrieval_only"
            elif args.resolution is not None and args.query_id is None:
                args.output /= "deployment"
    resolution, held_out = args.resolution, None
    if args.query_id is not None:
        if not benchmark or args.retrieval_only:
            parser.error("--query-id requires reranking with cath_benchmark or scope_benchmark")
        dataset = args.database.split("_")[0]
        held_out, *suffix = args.query_id.split("_")
        weights = json.loads(Path(__file__).with_name("weights.json").read_text())
        if (len(suffix) != 2 or not suffix[0].isalnum() or not suffix[1].isdigit()
                or held_out not in weights["held_out"]):
            parser.error("Expected an archived query ID with matching held-out weights, e.g. 7546_D_1")
        if source.stem.startswith("emd_5r_chimera_") and source.stem != f"emd_5r_chimera_{args.query_id}":
            parser.error("Map filename and --query-id disagree")
        if resolution is None:
            data_dir = args.data_dir or ROOT / "data_list"
            try:
                resolution = query_resolution(dataset, args.query_id, data_dir)
                check_map(source, dataset, args.query_id, data_dir)
            except FileNotFoundError as exc:
                parser.error(f"{exc}. Supply --resolution in Å or --data-dir with query lists and checksums")
            except ValueError as exc:
                parser.error(str(exc))
    elif args.data_dir is not None:
        parser.error("--data-dir requires --query-id")
    elif benchmark and not args.retrieval_only and resolution is None:
        parser.error("Specify --query-id for the benchmark, --resolution for new maps or --retrieval-only")
    pose_dir = args.output / (source.stem + "_top1")
    if args.top1_model:
        if resolution is None:
            parser.error("--top1-model requires --query-id or --resolution")
        if pose_dir.exists():
            parser.error(f"Pose directory already exists: {pose_dir}. Use a new --output directory.")
    if resolution is not None:
        if not math.isfinite(resolution) or resolution <= 0 or not 1 <= args.workers <= 10:
            parser.error("Expected positive resolution and 1 to 10 workers")
        if args.pdb_dir is None or not args.pdb_dir.is_dir():
            parser.error("Reranking requires --pdb-dir with the selected DateDB's domain PDBs")
        for key in ("feature_python", "fit_python"):
            value = getattr(args, key)
            executable = shutil.which(value) if value else None
            if not executable:
                parser.error(f"Set --{key.replace('_', '-')} or DISCOVERY_{key.upper()} to a Python executable")
            setattr(args, key, os.path.abspath(executable))
        print(f"Top-100 reranking at {resolution} Å, weights: {held_out or 'deployment'}", flush=True)
    else:
        print("Network retrieval only. Fitting and reranking are disabled.", flush=True)

    # Keep the network in a separate process so its large tensors and CUDA
    # context have been released by the time the CPU fits start.
    with tempfile.TemporaryDirectory(prefix="discovery-embedding-") as tmp:
        embedding = Path(tmp) / "query.pkl"
        command = [sys.executable, str(ROOT / "code/DensityTower/inference.py"),
                   str(source.parent), source.name, "--checkpoint", str(args.ckpt / "DensityTower.pth"),
                   "--device", args.device, "--output", str(embedding)]
        if args.threads is not None:
            command.extend(["--threads", str(args.threads)])
        subprocess.run(command, check=True)
        with embedding.open("rb") as stream:
            query, = pickle.load(stream)
    vectors, ids, labels, details = load_database(args.database, args.ckpt)
    pool, classes, order = retrieve(query, vectors, ids, labels)
    result = None
    if resolution is not None:
        print(f"Fitting {len(pool)} representatives on CPU", flush=True)
        result = rerank(args, pool, source, resolution, held_out)
    write_results(args.output, source.stem, ids, labels, details, order, classes, pool, result)
    if args.top1_model:
        print("Selecting and fitting a member of the first class", flush=True)
        ranking = args.output / (source.stem + "_result_uniq.tsv")
        subprocess.run([args.fit_python, str(Path(__file__).with_name("place.py")),
                        str(source), str(resolution), str(ranking), str(args.pdb_dir),
                        str(pose_dir)], check=True, env=cpu_environment())


if __name__ == "__main__":
    main()
