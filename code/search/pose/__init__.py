"""Select and locally refine a structure within the predicted Top-1 class."""

import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

from .correspondence import read_ca
from .overlap import MapScore, evaluate
from .refine import run
from .structure import atoms, export_candidate, save, with_xyz, xyz


def _digest(path):
    return hashlib.blake2b(Path(path).read_bytes(), digest_size=32).digest()


def refine_top1(mrc, resolution, raw_input, seed_pose, other_members, out):
    """Write selected.pdb and selection.json and return the selected structure ID.

    Provide an XYZ map with zero starts, a resolution in angstroms, the first
    member's original PDB and its fitted pose. Pass *all* remaining PDBs of
    this class in retrieval order. Class ranks are unchanged. The output
    directory must be new.
    """
    resolution = float(resolution)
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Expected a positive, finite resolution")
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        anchor = work / "anchor.pdb"
        export_candidate(raw_input, seed_pose, anchor)
        ms = MapScore(mrc, resolution)
        target = read_ca(anchor)
        seen = {_digest(raw_input)}
        scores = []
        for rank, path in enumerate([anchor, *other_members], 1):
            if rank != 1:
                digest = _digest(path)
                if digest in seen:
                    continue
                seen.add(digest)
            result = evaluate(ms, path, target, rank == 1)
            name = Path(raw_input if rank == 1 else path).stem
            scores.append(dict(result, rank=rank, path=path, name=name))

        # Keep the earliest member on ties. The rank is prior to deduplication.
        base = scores[0]
        best = max(scores, key=lambda item: item["score"])
        delta = best["score"] - base["score"]
        marginal = resolution > 6 and 0.005 < delta <= 0.02
        winner = best if delta > (0.02 if resolution > 6 else 0.005) else base

        def refine_one(item):
            lines = atoms(item["path"])
            if item["rank"] != 1:
                lines = with_xyz(lines, xyz(lines) @ item["mat"] + item["offset"])
            start = work / "start.pdb"
            save(start, lines)
            dest = work / f"refined_{item['rank']}.pdb"
            item["refinement"] = run(mrc, start, resolution, dest)
            item["fitted"] = dest
            return item["refinement"]["s1"]

        s0 = refine_one(winner)
        if marginal:
            # A small overlap gain at low resolution requires an independent
            # improvement in local correlation and adequate alignment coverage.
            s1 = refine_one(best)
            fraction = best["nmatch"] / max(base["nca"], best["nca"])
            if fraction >= 0.85 and s1 - s0 > 0.005:
                winner = best

        selection = {
            "candidate": winner["name"],
            "rank": winner["rank"],
            "refinement": winner["refinement"],
            "overlap_gain": delta,
            "marginal": marginal,
        }
        record = json.dumps(selection, indent=2, allow_nan=False)
        shutil.copyfile(winner["fitted"], out / "selected.pdb")
        (out / "selection.json").write_text(record)
    return winner["name"]
