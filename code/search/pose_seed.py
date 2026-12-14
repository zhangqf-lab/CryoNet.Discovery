"""Place a Top-1 representative and test both orientations of its long axis."""

from pathlib import Path

import mrcfile
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from fit_adapter import fit_pose


def prepare_pose(map_path, pdb_path, resolution, work):
    """Return a rigid pose in a canonical map. Call in the CPU Fit environment."""
    if resolution <= 0 or not np.isfinite(resolution):
        raise ValueError("Resolution must be positive in angstroms")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    fixed = work / "fixed.pdb"
    fit_pose(map_path, pdb_path, resolution, fixed)
    selected = work / "selected.pdb"
    _orient(map_path, fixed, resolution, selected)
    return selected


def _load(mrc, pdb):
    with mrcfile.open(mrc) as m:
        if (m.header.mapc, m.header.mapr, m.header.maps) != (1, 2, 3):
            raise ValueError("Expected MRC columns, rows and sections to be X, Y, Z.")
        if (m.header.nxstart, m.header.nystart, m.header.nzstart) != (0, 0, 0):
            raise ValueError("Expected an origin-based MRC with zero grid starts.")
        vox = np.array(m.voxel_size.tolist(), float)
        if not np.all(np.isfinite(vox)) or np.min(vox) <= 0 or np.ptp(vox) >= 1.0e-5:
            raise ValueError("Expected positive isotropic voxel spacing.")
        org = np.array(m.header.origin.tolist(), float)
        v = m.data.transpose(2, 1, 0).astype(float).copy()
    lines = Path(pdb).read_text().splitlines()
    atoms = [line for line in lines if line.startswith(("ATOM  ", "HETATM"))]
    if not atoms or any(line.startswith(("MODEL ", "ANISOU")) for line in lines):
        raise ValueError(
            "Use a single fitted model PDB without MODEL or ANISOU records."
        )
    x = np.array([[float(line[k : k + 8]) for k in (30, 38, 46)] for line in atoms])
    mass = np.array(
        [
            dict(C=12, N=14, S=32, O=16, P=31).get(line[76:78].strip(), 14)
            for line in atoms
        ]
    )
    return v, vox, org, lines, x, mass


def _save(fn, lines, y):
    i = 0
    result = []
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM")):
            line = line[:30] + "".join(f"{a:8.3f}" for a in y[i]) + line[54:]
            i += 1
        result.append(line)
    with fn.open("x") as handle:
        handle.write("\n".join(result) + "\n")


def _orient(mrc, pdb, res, out):
    vol, vox, org, lines, coords, mass = _load(mrc, pdb)
    # For a rigid body, the norm of the model density on a padded domain is invariant.
    # The map x model overlap equals sampling the Gaussian-smoothed map at each atom.
    if (
        len(coords) < 3
        or not np.all(np.isfinite(coords))
        or not np.all(np.isfinite(org))
    ):
        raise ValueError("Check atom coordinates and MRC origin.")
    center = np.average(coords, axis=0, weights=mass)
    offsets = coords - center
    ax = np.linalg.eigh((offsets.T * mass) @ offsets)[1][:, ::-1]
    axis = ax[:, 0]
    if not np.all(np.isfinite(vol)) or vol.std() == 0:
        raise ValueError("Expected finite map voxels with nonzero variance.")

    def sampler(sigma_a):
        pad = int(np.ceil(sigma_a * 4 / vox.min())) + 3
        smooth = gaussian_filter(np.pad(vol, pad), sigma_a / vox, mode="constant")
        g = spline_filter(smooth / smooth.std())

        def score(x):
            samples = map_coordinates(
                g, ((x - org) / vox).T + pad, order=3, mode="constant", prefilter=False
            )
            return float(samples @ mass / mass.sum())

        return score

    sigma = res / (np.pi * np.sqrt(2.0))
    score = sampler(sigma)
    smooth = sampler(max(sigma * 1.5, 1.6))
    # Keep the initial fit when no alternative strictly improves the score.
    candidates = [coords]
    # Also initialize at the density centroid with principal axes matched.
    # Only proper rotations are permitted. Retain the starting fit explicitly.
    grid = np.argwhere(vol > 0)
    if not len(grid):
        raise ValueError("No positive density")
    weights = vol[tuple(grid.T)]
    pts = grid * vox + org
    ctr = np.average(pts, axis=0, weights=weights)
    map_axis = np.linalg.eigh(((pts - ctr).T * weights) @ (pts - ctr))[1][:, -1]
    if map_axis @ axis < 0:
        map_axis = -map_axis
    tilt = np.cross(axis, map_axis)
    size = np.linalg.norm(tilt)
    match = Rotation.from_rotvec(
        tilt * np.arctan2(size, axis @ map_axis) / max(size, 1.0e-10)
    ).as_matrix()
    # Symmetric sampling of the full 360-degree spin in both directions.
    for origin, align in [(center, np.eye(3)), (ctr, match)]:
        for flip in [0, 1]:
            seeds = []
            for a in range(0, 360, 30):
                R = (
                    align
                    @ Rotation.from_rotvec(np.deg2rad(a) * axis).as_matrix()
                    @ Rotation.from_rotvec(np.pi * flip * ax[:, 1]).as_matrix()
                )
                x = offsets @ R.T + origin
                seeds.append((a, R, smooth(x)))
            # Keep nonadjacent spin maxima plus unrotated local start.
            selected = []
            for a, R, val in sorted(seeds, key=lambda z: -z[-1]):
                if all(abs((a - b + 180) % 360 - 180) >= 60 for b, _ in selected):
                    selected.append((a, R))
                if len(selected) == 3:
                    break
            if not flip and not any(a == 0 for a, _ in selected):
                selected.append((0, np.eye(3)))
            for a, seed in selected:

                def matrix(u):
                    return Rotation.from_rotvec(u[:3] / 12.0).as_matrix() @ seed

                def transform(u):
                    return offsets @ matrix(u).T + origin + u[3:]

                u = np.zeros(6)
                for obj in (smooth, score):
                    fit = minimize(
                        lambda z: -obj(transform(z)),
                        u,
                        method="L-BFGS-B",
                        bounds=[(-6, 6)] * 3 + [(-10, 10)] * 3,
                        options=dict(maxiter=90, ftol=1.0e-10, eps=1.0e-5),
                    )
                    if np.all(np.isfinite(fit.x)) and obj(transform(fit.x)) >= obj(
                        transform(u)
                    ):
                        u = fit.x
                candidates.append(transform(u))

    scores = [score(x) for x in candidates]
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite pose score")
    _save(out, lines, candidates[np.argmax(scores)])
