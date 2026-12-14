"""Align single-domain structures by alpha-carbon correspondence."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.SeqUtils import seq1


def read_ca(path):
    """Read the first model. Keep one CA per chain+residue including insertion code."""
    residues = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if not (line.startswith(("ATOM  ", "HETATM")) and line[12:16] == " CA "):
            continue
        if line[76:78].strip().upper() not in ("C", ""):
            continue
        name = line[17:20].upper()
        key = line[21:27]
        priority = (float(line[54:60].strip() or 0), line[16] == " ", line[16] == "A")
        if key not in residues or priority > residues[key][0]:
            xyz = [float(line[k : k + 8]) for k in (30, 38, 46)]
            residues[key] = (priority, name, xyz)
    if len(residues) < 3 or len({k[0] for k in residues}) != 1:
        raise ValueError(f"Need one chain with at least three alpha carbons in {path}")
    xyz = np.array([v[2] for v in residues.values()], float)
    if not np.isfinite(xyz).all():
        raise ValueError(f"Invalid CA coordinates in {path}")
    names = "".join(v[1] for v in residues.values())
    seq = seq1(
        names,
        custom_map={
            "MSE": "M",
            "FME": "M",
            "SMC": "C",
            "CSX": "C",
            "SEC": "C",
            "PYL": "K",
        },
    )
    seq = "".join(a if a in "ACDEFGHIKLMNPQRSTVWY" else "X" for a in seq)
    return xyz, seq


@lru_cache(maxsize=1)
def aligner():
    p = PairwiseAligner(mode="global")
    p.substitution_matrix = substitution_matrices.load("BLOSUM62")
    p.open_gap_score = -10.0
    p.extend_gap_score = -0.5
    return p


def ca_pairs(s, t):
    if len(s) <= len(t) and 0 <= t.find(s) == t.rfind(s):
        a = np.arange(len(s))
        return a, a + t.index(s)
    if len(t) < len(s) and 0 <= s.find(t) == s.rfind(t):
        b = np.arange(len(t))
        return b + s.index(t), b
    aa, bb = aligner().align(s, t)[0].aligned
    if not len(aa):
        raise ValueError("Alignment has no matches")
    a, b = (np.concatenate([np.arange(i, j) for i, j in blocks]) for blocks in (aa, bb))
    return a, b
