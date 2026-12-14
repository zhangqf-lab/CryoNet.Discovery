"""Protein-domain representatives and map-dependent ranking features.

The retrieval process only needs NumPy. Run the heavier calculations in the
post-processing environment, on the canonical map and original domain PDBs.
"""

import itertools
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FEATURE_NAMES = [
    "structure_rank",
    "distance",
    "votes5",
    "axis_error",
    "shape_affinity",
    "coarse_pose_cc",
    "fine_pose_cc",
    "mask_cc",
    "broad_cc",
    "high_cc",
    "local_cc",
    "atom_mean",
    "atom_q25",
    "atom_z",
    "coverage",
]


def select_candidates(distances, ids, labels, k=100):
    """Pick the first structure of each class in stable squared-L2 order.

    All input vectors follow DateDB order. Votes use the first five
    structures, including repeated classes. The tail keeps retrieval order.
    """
    distances = np.asarray(distances)
    if distances.shape != (len(ids),) or len(labels) != len(ids) or not len(ids):
        raise ValueError("Expected one distance and class per DateDB structure")
    if k < 1 or not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError("Expected k >= 1 and finite, nonnegative squared distances")
    order = np.argsort(distances, kind="stable")
    votes = Counter(str(labels[i]) for i in order[:5])
    pool, classes, seen = [], [], set()
    for pos, i in enumerate(order, 1):
        label = str(labels[i])
        if label in seen:
            continue
        seen.add(label)
        classes.append(label)
        if len(pool) < k:
            pool.append(
                {
                    "candidate": str(ids[i]),
                    "label": label,
                    "structure_rank": pos,
                    "distance": float(distances[i]),
                    "votes5": votes[label],
                }
            )
    return pool, classes, order


def canonical_map(src, dst):
    """Convert MRC axes and starts to physical XYZ for feature scoring and fitting.

    DensityTower must read the original file. Writing the cell parameters
    can change the last bit of the spacing used for network resampling.
    """
    import mrcfile

    dst = Path(dst)
    with mrcfile.open(str(src), permissive=True) as volume:
        header = volume.header
        axes = [int(header[k]) for k in ("mapc", "mapr", "maps")]
        if sorted(axes) != [1, 2, 3] or not np.allclose(header.cellb.tolist(), [90] * 3):
            raise ValueError("Expected an orthogonal MRC map with valid storage axes")
        voxel = np.array(volume.voxel_size.tolist(), dtype=float)
        if (
            not np.isfinite(voxel).all()
            or not np.all(voxel > 0)
            or not np.allclose(voxel, voxel[0])
        ):
            raise ValueError("Expected positive, isotropic voxel sizes")
        origin = np.array(header.origin.tolist(), dtype=float)
        if np.all(origin == 0):
            start = [int(header[k]) for k in ("nxstart", "nystart", "nzstart")]
            origin = np.array([start[axes.index(k)] for k in (1, 2, 3)]) * voxel
        if not np.isfinite(origin).all():
            raise ValueError("Invalid map origin")
        if volume.data is None or volume.data.ndim != 3 or np.iscomplexobj(volume.data):
            raise ValueError("Expected a real-valued 3D volume")
        # MRC data are stored in section, row, column order.
        order = [axes[::-1].index(k) for k in (3, 2, 1)]
        data = volume.data.transpose(order).copy()
        if not np.isfinite(data).all() or data.max() <= 0:
            raise ValueError("Map values must be finite and include positive density")
        if data.dtype != np.int16:
            data = data.astype(np.float32, copy=False)
        with mrcfile.new(str(dst), overwrite=False) as target:
            target.set_data(data)
            target.voxel_size = tuple(voxel)
            target.header.origin = tuple(origin)
            target.update_header_stats()
    return dst


def _model(path):
    """Use non-hydrogen ATOM coordinates from the first model and primary conformer."""
    xyz = []
    with Path(path).open("rb") as lines:
        for line in lines:
            if line.startswith(b"ENDMDL"):
                break
            if (
                line.startswith(b"ATOM  ")
                and line[16:17] in (b" ", b"A")
                and line[76:78].strip() not in (b"H", b"D")
            ):
                xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if not xyz or not np.isfinite(xyz).all():
        raise ValueError(f"Missing or invalid ATOM coordinates in {path}")
    return _descriptor(np.array(xyz), np.ones(len(xyz)))


def _descriptor(xyz, weights):
    """Return principal spreads, axes, centered coordinates and normalized masses."""
    weights = weights / weights.sum()
    center = weights @ xyz
    centered = xyz - center
    eig, axes = np.linalg.eigh(centered.T @ (centered * weights[:, None]))
    axes[:, 0] *= np.sign(np.linalg.det(axes))
    principal = centered @ axes
    return np.sqrt(eig.clip(0.01)), (center, axes), principal, weights


def _map_grid(path):
    # Read the original cell lengths as float32 divided by integer grid sizes.
    # A rounded float32 spacing here changes the local optimization trajectory.
    import mrcfile

    with mrcfile.open(str(path)) as source:
        header = source.header
        if tuple(map(int, (header.mapc, header.mapr, header.maps))) != (1, 2, 3):
            raise ValueError("Expected canonical XYZ MRC. Call canonical_map first.")
        step = np.array(header.cella.tolist(), dtype=np.float32) / np.array(
            [header.mx, header.my, header.mz], dtype=np.int32
        )
        grid = source.data.astype(np.float32, copy=True)
    z, y, x = np.nonzero(grid > 0)
    if not z.size:
        raise ValueError("Expected a map with positive density")
    xyz = np.column_stack([x, y, z]) * step
    values = grid[z, y, x]
    return grid, step, values, _descriptor(xyz, values.astype(float))


def _density_histogram(points, weights, radius):
    from scipy.ndimage import gaussian_filter

    # Odd number of bins keeps the center fixed under sign flips.
    n = 2 * radius + 1
    indices = np.rint(points / 3.0).astype(int) + radius
    grid = np.bincount(
        np.ravel_multi_index(indices.T, (n, n, n)), weights=weights, minlength=n**3
    ).reshape(n, n, n)
    smooth = gaussian_filter(grid, sigma=1.0, mode="constant")
    return np.sqrt(smooth / smooth.sum())


def _shape_affinity(ref, model, cache):
    radius = int(np.ceil(max(np.abs(ref[2]).max(), np.abs(model[2]).max()) / 3.0)) + 3
    radius = max(16, ((radius + 7) // 8) * 8)
    if radius not in cache:
        cache[radius] = _density_histogram(ref[2], ref[3], radius)
    a = cache[radius]
    b = _density_histogram(model[2], model[3], radius)
    # Both PCA frames are right-handed. Four sign choices preserve handedness.
    return max(np.sum(a * rot) for rot in (b, b[::-1, ::-1, :], b[::-1, :, ::-1], b[:, ::-1, ::-1]))


# Proper axis permutations only, in the reference and candidate principal-axis frames.
FRAMES = [
    m
    for order in itertools.permutations(range(3))
    for sign in itertools.product((-1, 1), repeat=3)
    for m in [np.eye(3)[list(order)] * sign]
    if np.linalg.det(m) > 0
]
STEP = 1.5


def _volume(points, weights, sigma):
    edge = np.max(np.abs(points), axis=0)
    origin = np.ceil((edge + 5 * sigma + 5) / STEP).astype(int)
    n = tuple(2 * origin + 3)
    coords = points / STEP + origin
    idx = np.floor(coords).astype(int)
    frac = coords - idx
    grid = np.zeros(n, dtype=float)
    for corner in itertools.product([0, 1], repeat=3):
        pos = idx + corner
        np.add.at(grid, tuple(pos.T), weights * np.prod(np.where(corner, frac, 1 - frac), axis=1))
    return grid, origin


def _target_field(ref, sigma):
    from scipy.ndimage import gaussian_filter

    grid, origin = _volume(ref[2], ref[3], sigma)
    blur = gaussian_filter(grid, sigma / STEP)
    norm = np.linalg.norm(blur)
    potential = gaussian_filter(blur, sigma / STEP) / norm
    return potential, origin


def _sample(field, points):
    from scipy.ndimage import map_coordinates

    grid, origin = field
    return map_coordinates(
        grid, (points / STEP + origin).T, order=1, mode="constant", prefilter=False
    )


def _pose_scores(fine_field, coarse_field, model, fine_sigma):
    """Compare Gaussian overlaps at coarse and map-dependent blur widths."""
    from scipy.ndimage import gaussian_filter
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation

    points, weights = model[2:]
    # The candidate's L2 norm is invariant under the rigid refinement.
    grid, _ = _volume(points, weights, 3.0)
    fine_norm = np.linalg.norm(gaussian_filter(grid, fine_sigma / STEP))
    coarse_norm = np.linalg.norm(gaussian_filter(grid, 3.0 / STEP))
    scored = [np.dot(weights, _sample(coarse_field, points @ rot)) / coarse_norm for rot in FRAMES]
    best = np.array([-np.inf, -np.inf])
    for i in np.argsort(scored)[-2:]:
        initial = points @ FRAMES[i]

        def transform(p, initial=initial):
            return Rotation.from_rotvec(p[:3]).apply(initial) + p[3:]

        def objective(p):
            return -np.dot(weights, _sample(coarse_field, transform(p))) / coarse_norm

        p = minimize(
            objective,
            np.zeros(6),
            method="L-BFGS-B",
            bounds=[(-0.8, 0.8)] * 3 + [(-6.0, 6.0)] * 3,
            options={"maxiter": 25, "ftol": 1e-7, "eps": 1e-4},
        ).x
        aligned = transform(p)
        current = np.array(
            [-objective(p), np.dot(weights, _sample(fine_field, aligned)) / fine_norm]
        )
        best = np.maximum(best, current)
    return best


def _reference(grid, step, values, descriptor, res):
    """Resample signed map and local contrast in a right-handed PCA frame."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    center, axes = descriptor[1]
    pt = descriptor[2]
    edge = np.ceil((np.max(np.abs(pt), axis=0) + 12) / STEP).astype(int)
    shape = tuple(2 * edge + 1)
    indices = np.indices(shape, dtype=float).reshape(3, -1).T
    native = (((indices - edge) * STEP) @ axes.T + center) / step
    signed = map_coordinates(
        grid, native[:, ::-1].T, order=1, mode="constant", prefilter=False
    ).reshape(shape)
    signed /= max(np.quantile(values, 0.90), 1.0e-10)
    # Fit smooth positive mass and refine against a narrower signed field at the deposited resolution.
    sigma = max(0.75, min(2.7, res / 4.0))
    pos = np.maximum(signed, 0)
    coarse = gaussian_filter(pos, 3.0 / STEP)
    fine = gaussian_filter(signed, sigma / STEP)
    background = gaussian_filter(signed, max(3.0, 0.85 * res) / STEP)
    localsd = np.sqrt(
        np.maximum(gaussian_filter(signed**2, max(3.0, 0.85 * res) / STEP) - background**2, 0.0)
    )
    local_z = (signed - background) / (localsd + 0.1)
    raw_low = gaussian_filter(signed, 3.8 / STEP)
    return {
        "coarse": (coarse, edge),
        "fine": (fine, edge),
        "signed": signed,
        "highpass": signed - raw_low,
        "z": (local_z, edge),
        "sigma": sigma,
        "origin": edge,
        "res": res,
    }


def _refine(points, weights, field):
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation

    def move(p):
        return Rotation.from_rotvec(p[:3]).apply(points) + p[3:]

    def loss(p):
        return -np.dot(weights, _sample(field, move(p)))

    p = minimize(
        loss,
        np.zeros(6),
        jac=False,
        method="L-BFGS-B",
        bounds=[(-0.8, 0.8)] * 3 + [(-6.0, 6.0)] * 3,
        options={"maxiter": 20, "ftol": 1.0e-8, "eps": 2.0e-4},
    ).x
    return move(p)


def _deposit(points, origin, shape):
    loc = points / STEP + origin
    start = np.floor(loc).astype(int)
    frac = loc - start
    mask = np.all((start >= 0) & (start + 1 < shape), axis=1)
    start = start[mask]
    frac = frac[mask]
    grid = np.zeros(shape, np.float32)
    for corner in itertools.product((0, 1), repeat=3):
        np.add.at(
            grid, tuple((start + corner).T), np.prod(np.where(corner, frac, 1.0 - frac), axis=1)
        )
    return grid


def _correlate(x, y):
    x = x - x.mean()
    y = y - y.mean()
    return float((x.ravel() @ y.ravel()) / max(1.0e-12, np.linalg.norm(x) * np.linalg.norm(y)))


def _density_scores(ref, m):
    """Refine the two best proper rotations on smooth and signed density fields."""
    from scipy.ndimage import gaussian_filter

    points, w = m[2:]
    coarse = ref["coarse"]
    start = np.array([w @ _sample(coarse, points @ rot) for rot in FRAMES])
    best_value = -np.inf
    for i in np.argsort(start)[-2:]:
        p = _refine(points @ FRAMES[i], w, coarse)
        p = _refine(p, w, ref["fine"])
        score = w @ _sample(ref["fine"], p)
        if score > best_value:
            best, best_value = p, score
    raw = ref["signed"]
    origin = ref["origin"]
    sigma = ref["sigma"]
    field = gaussian_filter(_deposit(best, origin, raw.shape), sigma / STEP)
    mask = field > 0.05 * field.max()
    broad = field > 0.01 * field.max()
    if mask.sum() < 2:
        raise ValueError("empty pose mask")
    cc = _correlate(field[mask], raw[mask])
    broad_cc = _correlate(field[broad], raw[broad])
    contrast = field - gaussian_filter(field, 3.8 / STEP)
    high_cc = _correlate(contrast[mask], ref["highpass"][mask])
    val = _sample((raw, origin), best)
    z = _sample(ref["z"], best)
    local_win = max(3.5, ref["res"] * 0.85) / STEP
    a = gaussian_filter(raw, local_win)
    b = gaussian_filter(field, local_win)
    cov = gaussian_filter(raw * field, local_win) - a * b
    var_a = np.maximum(gaussian_filter(raw**2, local_win) - a * a, 0)
    var_b = np.maximum(gaussian_filter(field**2, local_win) - b * b, 0)
    lcc = cov / (np.sqrt(var_a * var_b) + 1.0e-4)
    den_mass = np.maximum(raw, 0).sum()
    coverage = np.maximum(raw[mask], 0).sum() / max(den_mass, 1.0e-9)
    return (
        cc,
        broad_cc,
        high_cc,
        lcc[mask].mean(),
        val.mean(),
        np.quantile(val, 0.25),
        z.mean(),
        coverage,
    )


def build_features(map_path, resolution, pool, pdb_paths, workers=10):
    """Compute the common feature matrix in FEATURE_NAMES order.

    `pdb_paths` maps representative IDs to original, unfitted PDB files.
    Fit correlation is scored separately and is prepended by the caller.
    """
    resolution = float(resolution)
    if not np.isfinite(resolution) or resolution <= 0 or workers < 1:
        raise ValueError("Positive resolution and worker count required")
    if not pool or len({c["label"] for c in pool}) != len(pool):
        raise ValueError("Expected one representative per class")
    first_distance = float(pool[0]["distance"])
    if first_distance <= 0 or not np.isfinite(first_distance):
        raise ValueError("Log distance scaling requires a positive finite nearest distance")
    grid, step, values, reference_shape = _map_grid(map_path)
    reference_density = _reference(grid, step, values, reference_shape, resolution)
    sigma = min(3.0, max(1.25, resolution / 3.0))
    fine = _target_field(reference_shape, sigma)
    coarse = _target_field(reference_shape, 3.0) if sigma != 3.0 else fine
    cache = {}

    def feature(candidate):
        key = candidate["candidate"]
        model = _model(pdb_paths[key])
        axis_error = np.abs(np.log(reference_shape[0] / model[0])).mean()
        affinity = _shape_affinity(reference_shape, model, cache)
        coarse_cc, fine_cc = _pose_scores(fine, coarse, model, sigma)
        local_scores = _density_scores(reference_density, model)
        # Calibration read the unscaled local features from text. In particular,
        # preserve NumPy's float32 decimal representation before scaling in float64.
        raw = (axis_error, affinity, coarse_cc, fine_cc, *local_scores)
        scales = (-4, 8, 5, 5, 5, 5, 5, 5, 2, 2, 2, 5)
        return [
            -np.log(candidate["structure_rank"]),
            -3 * np.log(candidate["distance"] / first_distance),
            np.log1p(candidate["votes5"]),
            *(scale * float(str(x)) for scale, x in zip(scales, raw)),
        ]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        matrix = np.array(list(executor.map(feature, pool)))
    if matrix.shape != (len(pool), len(FEATURE_NAMES)) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid feature matrix: {matrix.shape}")
    return matrix
