"""Compute full ranking features in the CPU scoring environment."""
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

from features import FEATURE_NAMES, build_features, canonical_map
from fit_adapter import fit_candidates


def coefficients(resolution, held_out=None):
    """Choose a frozen model, without access to the query's class or rank."""
    model = json.loads(Path(__file__).with_name("weights.json").read_text())
    if model["features"] != ["density_cc"] + FEATURE_NAMES:
        raise ValueError("Reranking features do not match the coefficient order")
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Resolution must be positive and finite")
    if held_out is None:
        weights = model["deployment"]
    else:
        # Strict lookup prevents inadvertently using in-sample weights.
        weights = model["held_out"][held_out]
    beta = np.asarray(weights[int(resolution > model["high_low_threshold_A"])], dtype=np.float64)
    if beta.shape != (len(model["features"]),) or not np.isfinite(beta).all():
        raise ValueError("Invalid weights")
    return beta


def score_candidates(common, density_cc, beta):
    """Combine the native fit correlations and 15 scaled retrieval/map features."""
    common = np.asarray(common, dtype=np.float64)
    cc = np.asarray(density_cc, dtype=np.float64)
    if common.shape != (len(cc), len(FEATURE_NAMES)) or not np.isfinite(common).all():
        raise ValueError("Invalid feature matrix")
    good = np.isfinite(cc)
    if not good.any():
        warnings.warn("All density CC values missing. Ranking with a zero density term.")
    replacement = np.median(cc[good]) if good.any() else 0.0
    values = np.where(good, cc, replacement)
    scores = np.column_stack([5.0 * values, common]) @ beta
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite ranking scores")
    return scores, np.argsort(-scores, kind="stable")


def main(request_path):
    work = request_path.parent
    job = json.loads(request_path.read_text())
    pool = job["pool"]
    resolution = job["resolution"]
    beta = coefficients(resolution, job["held_out"])
    paths = {c["candidate"]: Path(job["pdb_dir"]) / (c["candidate"] + ".pdb") for c in pool}
    target = canonical_map(job["map"], work / "target.mrc")
    common = build_features(target, resolution, pool, paths, workers=job["workers"])
    cc = fit_candidates(target, list(paths.values()), resolution,
                        python=job["fit_python"], workers=job["workers"])
    scores, order = score_candidates(common, cc, beta)
    (work / "rank.json").write_text(json.dumps(
        {"order": order.tolist(), "scores": scores.tolist(), "cc": cc}, allow_nan=False
    ))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
