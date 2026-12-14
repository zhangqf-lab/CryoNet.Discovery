"""Rigid refinement on a candidate-centred density grid. Only a fitted PDB, a map and its resolution enter prediction."""

import itertools

import mrcfile
import numpy as np
from scipy import fft
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .structure import atoms, save, with_xyz, xyz


def load_pdb(p):
    rows = atoms(p)
    x = xyz(rows)
    occ = np.array([float(s[54:60]) for s in rows])
    b = np.array([float(s[60:66]) for s in rows])
    e = np.array(
        [
            {
                "C": 2.51,
                "N": 2.21,
                "O": 1.98,
                "S": 5.16,
                "P": 5.48,
                "SE": 7.0,
                "H": 0.0,
                "D": 0.0,
            }.get(s[76:78].strip().upper(), 2.5)
            for s in rows
        ]
    )
    if len(x) < 3 or not np.isfinite(x).all() or (occ * e).sum() <= 0:
        raise ValueError("invalid PDB")
    return rows, x, occ * e, b


def volume(mrc):
    with mrcfile.open(mrc) as m:
        h = m.header
        if (h.mapc, h.mapr, h.maps) != (1, 2, 3) or (
            h.nxstart,
            h.nystart,
            h.nzstart,
        ) != (0, 0, 0):
            raise ValueError("MRC requires XYZ axes and origin-based coordinates")
        step = np.array(m.voxel_size.tolist(), float)
        origin = np.array(h.origin.tolist(), float)
        v = m.data.transpose(2, 1, 0).astype(float).copy()
    if np.min(step) <= 0 or not np.isfinite(v).all() or not v.std() > 0:
        raise ValueError("invalid MRC")
    return spline_filter(np.pad(v / v.std(), 6)), step, origin - 6 * step


def density(x, w, b, res, radius):
    # The grid moves with the rigid body. Deconvolve linear splatting, group similar B factors.
    dx = min(1.0, res / 4.0)
    pad = max(10.0, 1.4 * res)
    org = x.min(axis=0) - pad
    shape = tuple(
        fft.next_fast_len(int(np.ceil((a + 2 * pad) / dx)) + 1) for a in np.ptp(x, axis=0)
    )
    q = (x - org) / dx
    g = np.floor(q).astype(int)
    f = q - g
    offsets = list(itertools.product((0, 1), repeat=3))
    ijk = [tuple((g + a).T) for a in offsets]
    ws = [w * np.prod(np.where(a, f, 1 - f), axis=1) for a in offsets]
    fr = np.ogrid[tuple(slice(0, n) for n in shape[:2] + (shape[2] // 2 + 1,))]
    fq = [(np.minimum(r, n - r) / float(n)).astype("f") for r, n in zip(fr, shape)]
    s2 = sum(r * r for r in fq) / (dx * dx)
    corr = np.ones_like(s2)
    for r in fq:
        corr *= np.sinc(r) ** 2
    rho_f = np.zeros_like(s2, dtype="complex64")
    groups = np.floor(np.clip(b, 0, 400) / 20)
    a = np.zeros(shape, dtype="f")
    for group in np.unique(groups):
        take = groups == group
        if w[take].sum() <= 0:
            continue
        a.fill(0)
        for u, z in zip(ijk, ws):
            np.add.at(a, tuple(j[take] for j in u), z[take])
        beff = max(0, float(np.average(b[take], weights=w[take]))) + 12.0
        rho_f += fft.rfftn(a) * np.exp(-0.25 * beff * s2)
    rho_f *= (s2 <= res**-2) / corr
    model = fft.irfftn(rho_f, shape)
    # Integrate in the union of atom-centred balls. No label or experimental-map support mask is used.
    tree = cKDTree(x[w > 0])
    low = np.maximum(0, g.min(0) - int(np.ceil(radius / dx)) - 1)
    high = np.minimum(shape, g.max(0) + int(np.ceil(radius / dx)) + 2)
    ix = np.indices(tuple(high - low)).reshape(3, -1).T + low
    p = ix * dx + org
    keep = np.flatnonzero(tree.query(p, distance_upper_bound=radius)[0] < radius)
    if len(keep) > 30000:
        keep = np.random.default_rng(20261214).choice(keep, 30000, replace=False)
    u = model[tuple(ix[keep].T)].astype(float)
    u -= u.mean()
    norm = np.linalg.norm(u)
    if not norm > 0:
        raise ValueError("No density contrast in the model mask")
    return p[keep], u / norm


def run(mrc, pdb, res, out):
    v, h, org = volume(mrc)
    lines, x, w, b = load_pdb(pdb)
    radius = 2.5
    p, u = density(x, w, b, res, radius)
    c = np.average(x, axis=0, weights=w)
    rg = max(5, np.sqrt(np.average(np.sum((x - c) ** 2, 1), weights=w)))
    off = p - c

    def move(y, z):
        return (y - c) @ Rotation.from_rotvec(z[:3] / rg).as_matrix().T + z[3:] + c

    def sample(points):
        return map_coordinates(v, ((points - org) / h).T, order=3, mode="constant", prefilter=False)

    def objective(z):
        # Project the spatial gradient on the three translation and three rotation directions.
        A = Rotation.from_rotvec(z[:3] / rg).as_matrix()
        y = off @ A.T
        xy = y + c + z[3:]
        q = sample(xy)
        q -= q.mean()
        norm = max(1e-10, np.linalg.norm(q))
        q /= norm
        cc = u @ q
        df = (u - cc * q) / norm
        eps = 0.035
        grad = np.stack([(sample(xy + j) - sample(xy - j)) / (2 * eps) for j in eps * np.eye(3)], 1)
        angle = np.linalg.norm(z[:3]) / rg
        a, b, d = z[:3] / rg
        W = np.array([[0.0, -d, b], [d, 0.0, -a], [-b, a, 0.0]])
        J = (
            np.eye(3) + W * 0.5
            if angle < 1.0e-5
            else np.eye(3)
            + W * ((1 - np.cos(angle)) / angle**2)
            + W @ W * ((angle - np.sin(angle)) / angle**3)
        )
        g = np.r_[df @ np.cross(y, grad) @ J / rg, df @ grad]
        penalty = 0.012 / res**2
        return float(-cc + penalty * (z @ z)), -g + 2 * penalty * z

    start_score = -objective(np.zeros(6))[0]
    bound = min(3.0, 0.4 * res)
    seed = np.random.default_rng(20261214)
    starts = [np.zeros(6)]
    if res > 6:
        # Resample nearby rotations and translations, then optimize promising separated starts.
        b = seed.standard_normal((160, 6))
        b[:, :3] *= min(0.15 * rg, 2.3)
        b[:, 3:] *= res * 0.18
        b = np.clip(b, -bound, bound)

        def fast(z):
            vals = sample(move(p, z))
            vals -= vals.mean()
            return float(u @ vals / max(np.linalg.norm(vals), 1.0e-10)) - 0.012 / res**2 * (z @ z)

        for j in np.argsort([-fast(z) for z in b]):
            if all(np.linalg.norm(b[j] - other) > 0.30 * res for other in starts):
                starts.append(b[j])
            if len(starts) >= 5:
                break

    def refine_one(z0):
        r = minimize(
            objective,
            z0,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-bound, bound)] * 6,
            options={"maxiter": 32, "ftol": 1.0e-8, "gtol": 1.0e-5},
        )
        z = r.x
        if not np.all(np.isfinite(z)) or -r.fun < start_score:
            z = np.zeros(6)
        # Limit change in direction relative to the anchoring pose.
        if np.linalg.norm(z[:3]) > np.radians(15) * rg:
            cap = np.radians(15) * rg / np.linalg.norm(z[:3])
            z = z * cap
        if -objective(z)[0] < start_score:
            z = np.zeros(6)
        return objective(z)[0], z, r

    trials = [refine_one(z0) for z0 in starts]
    _, z, r = min(trials, key=lambda t: t[0])
    y = move(x, z)
    save(out, with_xyz(lines, y))
    return {
        "s0": float(start_score),
        "s1": -float(objective(z)[0]) + 0.012 * float(z @ z) / res**2,
        "angle": float(np.degrees(np.linalg.norm(z[:3]) / rg)),
        "shift": float(np.linalg.norm(z[3:])),
        "parameters": z.tolist(),
        "nvox": len(u),
        "seed_objectives": [-a[0] for a in trials],
        "n_iter": int(r.nit),
        "status": str(r.message),
    }
