"""Compare all distinct structures in the predicted class by normalized density overlap."""

import itertools
import math

import mrcfile
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .correspondence import ca_pairs, read_ca
from .structure import atoms, fit_rigid, xyz


def axes(x, w):
    c = np.average(x, 0, weights=w)
    a = np.linalg.eigh(((x - c).T * w) @ (x - c))[1][:, ::-1]
    a[:, 2] = np.cross(a[:, 0], a[:, 1])
    return c, a


def features(lines):
    w = np.array(
        [
            {"H": 0, "D": 0, "C": 6, "N": 7, "O": 8, "P": 15, "S": 16, "SE": 20}.get(
                line[76:78].strip().upper(), 7
            )
            * float(line[54:60])
            for line in lines
        ]
    )
    return w


class MapScore:
    def __init__(self, mrc, resolution):
        with mrcfile.open(mrc) as m:
            h = m.header
            if (h.mapc, h.mapr, h.maps) != (1, 2, 3) or (h.nxstart, h.nystart, h.nzstart) != (
                0,
                0,
                0,
            ):
                raise ValueError("MRC requires XYZ axes and origin-based coordinates")
            self.vox = np.array(m.voxel_size.tolist(), float)
            self.org = np.array(m.header.origin.tolist(), float)
            v = m.data.transpose(2, 1, 0).astype(float).copy()
        self.sigma = max(resolution * 0.225, float(np.mean(self.vox)) * 0.64)
        self.broad = max(self.sigma * 1.65, 1.65)
        q = np.argwhere(v > 0)
        w = v[tuple(q.T)]
        if not len(w) or not np.isfinite(v).all():
            raise ValueError("Invalid map")
        self.center, self.ax = axes(q * self.vox + self.org, w)
        self.pad = int(np.ceil(4 * self.broad / self.vox.min())) + 3
        norm = np.sqrt((v * v).sum() * self.vox.prod())
        self.maps = []
        for s in [self.sigma, self.broad]:
            h = gaussian_filter(np.pad(v, self.pad), s / self.vox, mode="constant") / norm
            self.maps.append(spline_filter(h))

    def sample(self, x, lev=0):
        return map_coordinates(
            self.maps[lev],
            ((x - self.org) / self.vox).T + self.pad,
            order=3,
            mode="constant",
            prefilter=False,
        )

    def norm(self, x, w):
        # Integral of the self-product of an isotropic Gaussian mixture on an infinite grid.
        s = self.sigma
        pairs = cKDTree(x).query_pairs(r=6 * s, output_type="ndarray")
        v = w @ w
        for k in range(0, len(pairs), 100000):
            i, j = pairs[k : k + 100000].T
            dd = x[i] - x[j]
            v += 2 * (np.exp(-np.einsum("ij,ij->i", dd, dd) / (4 * s * s)) @ (w[i] * w[j]))
        return np.sqrt(v / (4 * np.pi * s * s) ** 1.5)


def align(x, y):
    a, b = fit_rigid(x, y)
    for cut in (8, 5, 3, 2):
        e = np.linalg.norm(x @ a + b - y, axis=1)
        ok = e <= max(cut, np.median(e))
        if ok.sum() < 5:
            break
        a, b = fit_rigid(x[ok], y[ok])
    return a, b, float(np.median(np.linalg.norm(x @ a + b - y, axis=1)))


def refine(ms, coords, w, lev, limit):
    center = np.average(coords, axis=0, weights=w)
    offset = coords - center
    scale = max(np.sqrt(np.average((offset**2).sum(1), weights=w)), 5)

    def transform(p):
        return offset @ Rotation.from_rotvec(p[:3] / scale).as_matrix().T + center + p[3:]

    def f(p):
        return -1000 * ms.sample(transform(p), lev) @ w / w.sum()

    u = np.zeros(6)
    size = limit
    fit = minimize(
        f,
        u,
        method="L-BFGS-B",
        bounds=[(-size, size)] * 6,
        options={"ftol": 1.0e-10, "maxiter": 35, "eps": 1.0e-5, "gtol": 1.0e-6},
    )
    if np.isfinite(fit.fun) and fit.fun <= f(u):
        u = fit.x
    return transform(u)


def evaluate(ms, p, target, anchor=False):
    raw = atoms(p)
    x = xyz(raw)
    w = features(raw)
    if not w.sum() > 0:
        raise ValueError(f"Invalid atom weights in {p}")
    a, s = read_ca(p)
    b, t = target
    i, j = ca_pairs(s, t)
    if anchor:
        cand = [("anchor", x)]
        med = 0.0
    else:
        r, d, med = align(a[i], b[j])
        cand = [("align", x @ r + d)]
    norm = ms.norm(x, w)
    if not anchor and (med > 1.5 or len(i) < 0.7 * max(len(s), len(t))):
        c, ax = axes(x, w)
        k = np.arange(0, len(x), max(1, len(x) // 300))
        proposals = []
        for perm in itertools.permutations(range(3)):
            mat = ms.ax[:, perm]
            for sx, sy in itertools.product([-1, 1], repeat=2):
                m = ax @ np.diag([sx, sy, sx * sy * np.linalg.det(mat)]) @ mat.T
                score = ms.sample((x[k] - c) @ m + ms.center, 1) @ w[k]
                proposals.append((score, m))
        for _, m in sorted(proposals, key=lambda pair: -pair[0], reverse=False)[:2]:
            cand.append(("axes", (x - c) @ m + ms.center))
    best = None
    for kind, seed in cand:
        y = seed
        if kind == "axes" or med > 1.5:
            y = refine(ms, y, w, 1, 6.0)
        if not anchor:
            y = refine(ms, y, w, 0, 3.0)
        score = float(ms.sample(y) @ w / norm)
        if best is None or best[0] < score:
            best = (score, y)
    score, y = best
    if not math.isfinite(score):
        raise ValueError(f"Non-finite overlap for {p}")
    m, tr = fit_rigid(x, y)
    if np.max(np.abs(x @ m + tr - y)) >= 1e-4:
        raise ValueError(f"Could not reconstruct rigid pose for {p}")
    return {
        "score": score,
        "nca": len(a),
        "nmatch": len(i),
        "mat": m.tolist(),
        "offset": tr.tolist(),
    }
