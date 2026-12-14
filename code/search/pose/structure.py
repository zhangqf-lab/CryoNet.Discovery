"""Preserve deposited atom records under a fixed rigid pose. Requires only the candidate and fitted coordinates."""

from pathlib import Path

import numpy as np


def atoms(path):
    a = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM  ", "HETATM")):
            a.append(line)
    if not a:
        raise ValueError("Empty PDB")
    return a


def xyz(lines):
    return np.array([[float(line[k : k + 8]) for k in [30, 38, 46]] for line in lines], float)


def save(p, lines):
    Path(p).write_text("\n".join(lines) + "\nEND\n")


def with_xyz(lines, pts):
    if len(lines) != len(pts) or not np.isfinite(pts).all():
        raise ValueError("Invalid transformed coordinates")
    result = [
        line[:30] + "".join(f"{x:8.3f}" for x in u) + line[54:] for line, u in zip(lines, pts)
    ]
    if any(len(line) != len(r) for line, r in zip(lines, result)):
        raise ValueError("Transformed coordinates exceed PDB field width")
    return result


def fit_rigid(x, y):
    if len(x) < 3 or x.shape != y.shape:
        raise ValueError("Need three or more matched atoms")
    c = x.mean(0)
    d = y.mean(0)
    u, s, v = np.linalg.svd((x - c).T @ (y - d))
    if s[1] < 1.0e-9:
        raise ValueError("Collinear anchors")
    m = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    if not np.linalg.det(m) > 0.9999999:
        raise ValueError("Invalid rigid transform")
    return m, d - c @ m


def match(src, pose):
    """Match a reordered subset and recover a proper rigid transform for omitted atoms.

    Only complete correspondences with sub-0.006 Å rounding errors are accepted.
    All printed fitted coordinates are reused. All remaining fields come from the
    source candidate. This interface handles a single rigid protein domain.
    """

    def key(line):
        at = line[12:16].strip()
        return (line[21:27], ("SD" if line[17:20] == "MSE" and at == "SE" else at))

    lookup = {}
    for j, line in enumerate(src):
        k = key(line)
        if k not in lookup or (line[16] in (" ", "A") and src[lookup[k]][16] not in (" ", "A")):
            lookup[k] = j
    j = np.array([lookup.get(key(line), -1) for line in pose])
    matched = j >= 0
    x = xyz(src)
    y = xyz(pose)
    keep = matched.copy()
    for _ in range(4):
        m, t = fit_rigid(x[j[keep]], y[keep])
        errs = np.linalg.norm(x[j] @ m + t - y, axis=1)
        ok = (errs < 0.006) & matched
        if np.array_equal(keep, ok):
            break
        keep = ok
    if keep.sum() != len(pose):
        raise ValueError(f"low correspondence {keep.sum()} / {len(pose)}")
    if len(set(j[keep])) != keep.sum():
        raise ValueError("Ambiguous correspondence in fitted file")
    x_new = x @ m + t
    x_new[j[keep]] = y[keep]
    return with_xyz(src, x_new)


def export_candidate(source, fit, output):
    for path in (source, fit):
        if sum(s.startswith("MODEL ") for s in Path(path).read_text().splitlines()) > 1:
            raise ValueError("Multiple PDB models are unsupported")
    save(output, match(atoms(source), atoms(fit)))
