from __future__ import annotations

import multiprocessing as mp
import os
import pathlib
from typing import List, Optional, Tuple

import numpy as np

from cryonet.np.protein import Protein as AF2_Protein
from cryonet.libs.structure.hy36 import decode_chain_id
from cryonet.libs.structure.protein_complex import ProteinComplex
from cryonet.libs.structure import protein_io


def _model_to_af2_prot(model) -> AF2_Protein:
    if isinstance(model, AF2_Protein):
        return model
    if isinstance(model, ProteinComplex):
        return protein_io.complex_to_array_protein(model, mode="observed")
    if isinstance(model, str):
        return protein_io.read_pdb(model)
    raise TypeError(f"Unsupported structure model type: {type(model)}")


def _is_pdb_atom_line(line: str) -> bool:
    return line.startswith(("ATOM  ", "HETATM"))


def _pdb_atom_coord(line: str) -> Optional[np.ndarray]:
    try:
        return np.array(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])],
            dtype=np.float32,
        )
    except ValueError:
        return None


def _pdb_atom_chain_index(line: str) -> int:
    return ord(line[21]) if len(line) > 21 else 0


def _pdb_atom_name(line: str) -> str:
    return line[12:16].strip()


def _pdb_atom_element(line: str) -> str:
    element = line[76:78].strip() if len(line) >= 78 else ""
    if element:
        return element.upper()
    name = _pdb_atom_name(line).lstrip("0123456789")
    return name[:1].upper()


def _pdb_ca_coords_for_overlap(path: str) -> np.ndarray:
    coords = []
    with open(path) as handle:
        for line in handle:
            if not _is_pdb_atom_line(line) or _pdb_atom_name(line) != "CA":
                continue
            coord = _pdb_atom_coord(line)
            if coord is not None:
                coords.append(coord)
    return np.asarray(coords, dtype=np.float32).reshape((-1, 3))


def _pdb_atom_coords_for_overlap(path: str) -> np.ndarray:
    coords = []
    with open(path) as handle:
        for line in handle:
            if not _is_pdb_atom_line(line):
                continue
            if _pdb_atom_element(line) in ("H", "D"):
                continue
            coord = _pdb_atom_coord(line)
            if coord is not None:
                coords.append(coord)
    return np.asarray(coords, dtype=np.float32).reshape((-1, 3))


def _pdb_ca_coords_by_chain(path: str) -> dict:
    chains = {}
    with open(path) as handle:
        for line in handle:
            if not _is_pdb_atom_line(line) or _pdb_atom_name(line) != "CA":
                continue
            coord = _pdb_atom_coord(line)
            if coord is None:
                continue
            chains.setdefault(_pdb_atom_chain_index(line), []).append(coord)
    return {chain_idx: np.asarray(coords, dtype=np.float32) for chain_idx, coords in chains.items()}


def _pdb_atom_coords_by_chain(path: str) -> dict:
    chains = {}
    with open(path) as handle:
        for line in handle:
            if not _is_pdb_atom_line(line):
                continue
            if _pdb_atom_element(line) in ("H", "D"):
                continue
            coord = _pdb_atom_coord(line)
            if coord is None:
                continue
            chains.setdefault(_pdb_atom_chain_index(line), []).append(coord)
    return {chain_idx: np.asarray(coords, dtype=np.float32) for chain_idx, coords in chains.items()}


def _ca_coords_for_overlap(model) -> np.ndarray:
    if isinstance(model, str):
        return _pdb_ca_coords_for_overlap(model)
    prot = _model_to_af2_prot(model)
    ca_mask = prot.atom_mask[:, 1].astype(np.bool_)
    return prot.atom_positions[ca_mask, 1].astype(np.float32)


def _atom_coords_for_overlap(model) -> np.ndarray:
    if isinstance(model, str):
        return _pdb_atom_coords_for_overlap(model)
    prot = _model_to_af2_prot(model)
    atom_mask = prot.atom_mask.astype(np.bool_)
    return prot.atom_positions[atom_mask].astype(np.float32)


def _atom_coords_by_chain(model) -> dict:
    if isinstance(model, str):
        return _pdb_atom_coords_by_chain(model)
    prot = _model_to_af2_prot(model)
    atom_mask = prot.atom_mask.astype(np.bool_)
    coords = prot.atom_positions[atom_mask].astype(np.float32)
    chain_indices = np.broadcast_to(prot.chain_index[:, None], prot.atom_mask.shape)[atom_mask]
    chains = {}
    for chain_idx in np.unique(chain_indices):
        chains[int(chain_idx)] = coords[chain_indices == chain_idx]
    return chains


def _ca_coords_by_chain(model) -> dict:
    if isinstance(model, str):
        return _pdb_ca_coords_by_chain(model)
    prot = _model_to_af2_prot(model)
    ca_mask = prot.atom_mask[:, 1].astype(np.bool_)
    coords = prot.atom_positions[ca_mask, 1].astype(np.float32)
    chain_indices = prot.chain_index[ca_mask]
    chains = {}
    for chain_idx in np.unique(chain_indices):
        chains[int(chain_idx)] = coords[chain_indices == chain_idx]
    return chains


_NEIGHBOR_CELL_OFFSETS = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
)


def _grid_index(coords: np.ndarray, cell_size: float) -> dict:
    cells = np.floor(coords / cell_size).astype(np.int32)
    index = {}
    for cell, coord in zip(cells, coords):
        key = (int(cell[0]), int(cell[1]), int(cell[2]))
        index.setdefault(key, []).append(coord)
    for key, values in list(index.items()):
        index[key] = np.asarray(values, dtype=np.float32)
    return index


def _count_close_to_index(query: np.ndarray, target_index: dict, distance_cutoff: float) -> int:
    cutoff2 = float(distance_cutoff) ** 2
    cell_size = float(distance_cutoff)
    query_cells = np.floor(query / cell_size).astype(np.int32)
    found = 0
    for coord, cell in zip(query, query_cells):
        cx, cy, cz = int(cell[0]), int(cell[1]), int(cell[2])
        hit = False
        for dx, dy, dz in _NEIGHBOR_CELL_OFFSETS:
            candidates = target_index.get((cx + dx, cy + dy, cz + dz))
            if candidates is None:
                continue
            if (((candidates - coord) ** 2).sum(axis=1) <= cutoff2).any():
                hit = True
                break
        if hit:
            found += 1
    return found


def _spatial_coord_overlap_fraction_grid(coords1: np.ndarray, coords2: np.ndarray, distance_cutoff: float) -> Tuple[float, float]:
    index1 = _grid_index(coords1, distance_cutoff)
    index2 = _grid_index(coords2, distance_cutoff)
    found1 = _count_close_to_index(coords1, index2, distance_cutoff)
    found2 = _count_close_to_index(coords2, index1, distance_cutoff)
    return found1 / len(coords1), found2 / len(coords2)


def _spatial_coord_overlap_fraction(coords1: np.ndarray, coords2: np.ndarray, distance_cutoff: float) -> Tuple[float, float]:
    if coords1.size == 0 or coords2.size == 0:
        return 0.0, 0.0
    if float(distance_cutoff) <= 0:
        return 0.0, 0.0
    if len(coords1) * len(coords2) > 2_000_000:
        return _spatial_coord_overlap_fraction_grid(coords1, coords2, distance_cutoff)

    cutoff2 = float(distance_cutoff) ** 2
    found1 = 0
    for start in range(0, len(coords1), 256):
        dist2 = ((coords1[start : start + 256, None, :] - coords2[None, :, :]) ** 2).sum(axis=2)
        found1 += int((dist2.min(axis=1) <= cutoff2).sum())

    found2 = 0
    for start in range(0, len(coords2), 256):
        dist2 = ((coords2[start : start + 256, None, :] - coords1[None, :, :]) ** 2).sum(axis=2)
        found2 += int((dist2.min(axis=1) <= cutoff2).sum())

    return found1 / len(coords1), found2 / len(coords2)


def spatial_ca_overlap_fraction(model1, model2, distance_cutoff: float = 3.0) -> Tuple[float, float]:
    coords1 = _ca_coords_for_overlap(model1)
    coords2 = _ca_coords_for_overlap(model2)
    return _spatial_coord_overlap_fraction(coords1, coords2, distance_cutoff)


def spatial_atom_clash_fraction(model1, model2, distance_cutoff: float = 2.0) -> Tuple[float, float]:
    coords1 = _atom_coords_for_overlap(model1)
    coords2 = _atom_coords_for_overlap(model2)
    return _spatial_coord_overlap_fraction(coords1, coords2, distance_cutoff)


def max_inter_chain_ca_overlap(model, distance_cutoff: float = 3.0) -> Tuple[float, Tuple[Optional[int], Optional[int]]]:
    """Return the worst inter-chain CA-neighborhood overlap fraction in one model."""
    chains = _ca_coords_by_chain(model)
    chain_ids = sorted(chains)
    if len(chain_ids) < 2:
        return 0.0, (None, None)

    cutoff2 = float(distance_cutoff) ** 2
    worst = 0.0
    worst_pair = (None, None)
    for idx, chain_a in enumerate(chain_ids):
        coords_a = chains[chain_a]
        if coords_a.size == 0:
            continue
        for chain_b in chain_ids[idx + 1:]:
            coords_b = chains[chain_b]
            if coords_b.size == 0:
                continue
            found_a = 0
            for start in range(0, len(coords_a), 256):
                dist2 = ((coords_a[start : start + 256, None, :] - coords_b[None, :, :]) ** 2).sum(axis=2)
                found_a += int((dist2.min(axis=1) <= cutoff2).sum())
            found_b = 0
            for start in range(0, len(coords_b), 256):
                dist2 = ((coords_b[start : start + 256, None, :] - coords_a[None, :, :]) ** 2).sum(axis=2)
                found_b += int((dist2.min(axis=1) <= cutoff2).sum())
            overlap = max(found_a / len(coords_a), found_b / len(coords_b))
            if overlap > worst:
                worst = overlap
                worst_pair = (chain_a, chain_b)
    return worst, worst_pair


def has_inter_chain_ca_overlap(model, found_value: float = 0.1, distance_cutoff: float = 3.0) -> bool:
    overlap, _ = max_inter_chain_ca_overlap(model, distance_cutoff=distance_cutoff)
    return overlap >= float(found_value)


def max_inter_chain_atom_clash(model, distance_cutoff: float = 2.0) -> Tuple[float, Tuple[Optional[int], Optional[int]]]:
    """Return the worst inter-chain heavy-atom clash fraction in one model."""
    chains = _atom_coords_by_chain(model)
    chain_ids = sorted(chains)
    if len(chain_ids) < 2:
        return 0.0, (None, None)

    worst = 0.0
    worst_pair = (None, None)
    for idx, chain_a in enumerate(chain_ids):
        coords_a = chains[chain_a]
        if coords_a.size == 0:
            continue
        for chain_b in chain_ids[idx + 1:]:
            coords_b = chains[chain_b]
            if coords_b.size == 0:
                continue
            clash_a, clash_b = _spatial_coord_overlap_fraction(coords_a, coords_b, distance_cutoff)
            clash = max(clash_a, clash_b)
            if clash > worst:
                worst = clash
                worst_pair = (chain_a, chain_b)
    return worst, worst_pair


def has_inter_chain_atom_clash(model, found_value: float = 0.1, distance_cutoff: float = 2.0) -> bool:
    clash, _ = max_inter_chain_atom_clash(model, distance_cutoff=distance_cutoff)
    return clash >= float(found_value)


def spatial_geometry_conflict(
    model1,
    model2,
    *,
    ca_found_value: float = 0.5,
    ca_distance_cutoff: float = 3.0,
    atom_clash_found_value: float = 0.0,
    atom_clash_distance_cutoff: float = 2.0,
) -> Tuple[bool, dict]:
    """Check pairwise CA overlap and optional heavy-atom clash."""
    found1, found2 = spatial_ca_overlap_fraction(model1, model2, distance_cutoff=ca_distance_cutoff)
    ca_conflict = (found1 >= ca_found_value) or (found2 >= ca_found_value)
    clash1 = clash2 = 0.0
    atom_conflict = False
    if atom_clash_found_value is not None and float(atom_clash_found_value) > 0:
        clash1, clash2 = spatial_atom_clash_fraction(
            model1,
            model2,
            distance_cutoff=atom_clash_distance_cutoff,
        )
        atom_conflict = (clash1 >= atom_clash_found_value) or (clash2 >= atom_clash_found_value)
    return ca_conflict or atom_conflict, {
        "ca": (found1, found2),
        "atom_clash": (clash1, clash2),
        "ca_conflict": ca_conflict,
        "atom_conflict": atom_conflict,
    }


def find_seq(bb_frags: List[AF2_Protein], templ_prot: AF2_Protein, max_match_distance: float = np.inf) -> list:
    """Find backbone fragments that match one template sequence segment."""
    matches = []
    templ_seq = protein_io.aatype2seq(templ_prot.aatype)
    for bb_idx, bb_prot in enumerate(bb_frags):
        bb_seq = protein_io.aatype2seq(bb_prot.aatype)
        s_idx = templ_seq.find(bb_seq)
        if s_idx == -1:
            continue
        e_idx = s_idx + len(bb_seq)
        bb_mask = bb_prot.atom_mask[:, 1].astype(np.bool_)
        templ_mask = templ_prot.atom_mask[s_idx:e_idx][:, 1].astype(np.bool_)
        mask = bb_mask & templ_mask
        bb_positions = bb_prot.atom_positions[mask, 1]
        templ_positions = templ_prot.atom_positions[s_idx:e_idx][mask, 1]
        dist_pos = np.linalg.norm(templ_positions - bb_positions, axis=1)
        if (mask.sum() > 5) and (dist_pos.mean() <= max_match_distance):
            matches.append((bb_idx, s_idx, e_idx))
    return matches


def is_two_pdb_overlap(
    pdbfile1,
    pdbfile2,
    found_value=0.5,
    mode="both",
    atom_clash_found_value: float = 0.0,
    atom_clash_distance_cutoff: float = 2.0,
) -> bool:
    """Check whether two models overlap or clash geometrically."""
    assert mode in ("left", "right", "both")
    found1, found2 = spatial_ca_overlap_fraction(pdbfile1, pdbfile2)
    if mode == "left":
        overlapped = found1 >= found_value
    elif mode == "right":
        overlapped = found2 >= found_value
    else:
        overlapped = (found1 >= found_value) or (found2 >= found_value)
    if overlapped:
        return True
    if atom_clash_found_value is None or float(atom_clash_found_value) <= 0:
        return False
    clash1, clash2 = spatial_atom_clash_fraction(
        pdbfile1,
        pdbfile2,
        distance_cutoff=atom_clash_distance_cutoff,
    )
    if mode == "left":
        return clash1 >= atom_clash_found_value
    if mode == "right":
        return clash2 >= atom_clash_found_value
    return (clash1 >= atom_clash_found_value) or (clash2 >= atom_clash_found_value)


def _pool_size(workers: Optional[int] = None) -> int:
    if workers is not None:
        return max(1, int(workers))
    return max(1, os.cpu_count() or 1)


def is_overlap(
    dok_file,
    domain_paths,
    found_value=0.5,
    disable_mp=False,
    workers: Optional[int] = None,
    atom_clash_found_value: float = 0.0,
    atom_clash_distance_cutoff: float = 2.0,
):
    """Compare one docked model against a list of existing domain paths."""
    if domain_paths is None or len(domain_paths) == 0:
        return False, []

    if not isinstance(dok_file, str) or any(not isinstance(dpath, str) for dpath in domain_paths):
        disable_mp = True

    overlapped_paths = []
    result_list = []
    max_workers = _pool_size(workers)

    if disable_mp or max_workers <= 1:
        for dpath in domain_paths:
            overlapped = is_two_pdb_overlap(
                dok_file,
                dpath,
                found_value,
                atom_clash_found_value=atom_clash_found_value,
                atom_clash_distance_cutoff=atom_clash_distance_cutoff,
            )
            result_list.append(overlapped)
            if overlapped:
                overlapped_paths.append(dpath)
        return any(result_list), overlapped_paths

    with mp.Pool(max_workers) as pool:
        handles = [
            (
                pool.apply_async(
                    is_two_pdb_overlap,
                    (dok_file, dpath, found_value),
                    {
                        "atom_clash_found_value": atom_clash_found_value,
                        "atom_clash_distance_cutoff": atom_clash_distance_cutoff,
                    },
                ),
                dpath,
            )
            for dpath in domain_paths
        ]
        for handle, dpath in handles:
            overlapped = handle.get()
            result_list.append(overlapped)
            if overlapped:
                overlapped_paths.append(dpath)
    return any(result_list), overlapped_paths


def is_overlap_fast(
    dok_file,
    domain_paths,
    found_value=0.5,
    atom_clash_found_value: float = 0.0,
    atom_clash_distance_cutoff: float = 2.0,
):
    """In-process overlap/clash check for hot placement loops."""
    if domain_paths is None or len(domain_paths) == 0:
        return False, []

    overlapped_paths = []
    for dpath in domain_paths:
        found1, found2 = spatial_ca_overlap_fraction(dok_file, dpath)
        conflict = (found1 >= found_value) or (found2 >= found_value)
        if (
            not conflict
            and atom_clash_found_value is not None
            and float(atom_clash_found_value) > 0
        ):
            clash1, clash2 = spatial_atom_clash_fraction(
                dok_file,
                dpath,
                distance_cutoff=atom_clash_distance_cutoff,
            )
            conflict = (clash1 >= atom_clash_found_value) or (clash2 >= atom_clash_found_value)
        if conflict:
            overlapped_paths.append(dpath)
    return bool(overlapped_paths), overlapped_paths


def read_prd_pdb(prd_pdb: str, min_frag_size=5, full_padding=True):
    """Read predicted backbone PDB and split it into non-gapped fragments."""
    seq_dict = protein_io.read_pdb_seq(prd_pdb)
    assert len(seq_dict) > 0, f"Expect more than 1 sequence in {prd_pdb}, but got 0"
    frags = protein_io.read_gapped_pdb(
        prd_pdb,
        min_prot_size=min_frag_size,
        full_padding=full_padding,
    )
    return seq_dict, frags


def combine_pdb(pdb_files, pdb_file_seqs, pdb_file_types, out_file):
    """Combine chain PDB files into one output PDB with preserved SEQRES."""
    ch_idx = 0
    aatype = []
    atom_positions = []
    atom_mask = []
    residue_index = []
    chain_index = []
    b_factors = []

    new_seq_dict = {}
    for idx, pdbfile in enumerate(pdb_files):
        seq = pdb_file_seqs[idx]
        ch_type = pdb_file_types[idx]
        prot = protein_io.read_pdb(pdbfile, full_padding=True)
        if ch_type in ("Antibody", "Multimer"):
            ch1_start = 0
            while True:
                ch1_end = seq.find("X" * 15, ch1_start)
                ch1_end = ch1_end if ch1_end != -1 else len(seq)
                length = ch1_end - ch1_start
                aatype.append(prot.aatype[ch1_start:ch1_end])
                atom_positions.append(prot.atom_positions[ch1_start:ch1_end])
                atom_mask.append(prot.atom_mask[ch1_start:ch1_end])
                residue_index.append(np.arange(length))
                chain_index.append(np.ones(length) * ch_idx)
                b_factors.append(prot.b_factors[ch1_start:ch1_end])
                new_seq_dict[ch_idx] = seq[ch1_start:ch1_end]
                ch_idx += 1
                if ch1_end == len(seq):
                    break
                ch1_start = ch1_end + 15
        else:
            aatype.append(prot.aatype)
            atom_positions.append(prot.atom_positions)
            atom_mask.append(prot.atom_mask)
            residue_index.append(np.arange(len(seq)))
            chain_index.append(np.ones(len(seq)) * ch_idx)
            b_factors.append(prot.b_factors)
            new_seq_dict[ch_idx] = seq
            ch_idx += 1

    protein_io.save_as_pdb(
        np.concatenate(aatype),
        np.concatenate(residue_index),
        np.concatenate(atom_positions),
        np.concatenate(atom_mask),
        out_file,
        b_factors=np.concatenate(b_factors),
        asym_id=np.concatenate(chain_index),
        full_seq=new_seq_dict,
        occupancies=None,
        ss_coding=[1, 2, 3],
        write_ss=False,
        gap_ter_threshold=10,
    )


def replace_domain_atom_positions(
    atom_positions: np.ndarray,
    domain: list,
    source_prot: AF2_Protein,
    *,
    assume_domain_order: bool = False,
) -> np.ndarray:
    """Replace one domain region in a full chain atom37 array."""
    updated = atom_positions.copy()
    source_len = source_prot.atom_positions.shape[0]
    domain_len = sum(e - s + 1 for s, e in domain)

    if source_len == atom_positions.shape[0]:
        for s, e in domain:
            updated[s : e + 1] = source_prot.atom_positions[s : e + 1]
        return updated

    if assume_domain_order and source_len <= domain_len:
        offset = 0
        for s, e in domain:
            seg_len = e - s + 1
            take = min(seg_len, source_len - offset)
            if take <= 0:
                break
            updated[s : s + take] = source_prot.atom_positions[offset : offset + take]
            offset += take
        if offset > 0:
            return updated

    if source_len != domain_len:
        residue_index = np.asarray(source_prot.residue_index, dtype=np.int64)
        if residue_index.size == source_len and residue_index.size > 0:
            covered = np.zeros(source_len, dtype=np.bool_)
            for s, e in domain:
                mask = (residue_index >= s) & (residue_index <= e)
                if not np.any(mask):
                    continue
                updated[residue_index[mask]] = source_prot.atom_positions[mask]
                covered |= mask
            if covered.any():
                return updated
        raise ValueError(f"Docked fragment length {source_len} does not match domain length {domain_len}")

    offset = 0
    for s, e in domain:
        length = e - s + 1
        updated[s : e + 1] = source_prot.atom_positions[offset : offset + length]
        offset += length
    return updated


def get_pdb_regions(bb_pdb_file, chain_name, domain):
    prd_seq_dict, bb_frags = read_prd_pdb(bb_pdb_file, min_frag_size=5, full_padding=False)
    chain_id = decode_chain_id(chain_name)

    chain_bb_prots = [bb_prot for bb_prot in bb_frags if bb_prot.chain_index[0] == chain_id]
    chain_bb_prots.sort(key=lambda x: x.residue_index[0])
    bb_prot = chain_bb_prots[0]
    for prot in chain_bb_prots[1:]:
        bb_prot = bb_prot + prot

    bb_prot = protein_io.fill_protein_to_nongapped(
        bb_prot,
        {chain_name: prd_seq_dict[chain_name]},
        full_padding=True,
    )

    mask = np.zeros_like(bb_prot.atom_mask[:, 1])
    for s, e in domain:
        mask[s : e + 1] = 1.0
    mask = mask.astype(np.bool_) & bb_prot.atom_mask[:, 1].astype(np.bool_)

    bb_prot_sub = bb_prot.filter_by_mask(mask)
    assert bb_pdb_file.endswith("_pd_tr_ca.pdb"), bb_pdb_file
    chain_pdb_file = bb_pdb_file.replace("_pd_tr_ca.pdb", f"_bb_rv{chain_name}.pdb")
    protein_io.save_prot_as_pdb(bb_prot_sub, chain_pdb_file, prd_seq_dict[chain_name])
    return chain_pdb_file


def load_bb_atoms_as_dictionary(chain_pdb_file):
    residues = {}
    with open(chain_pdb_file) as handle:
        for line in handle:
            if line.startswith("ATOM"):
                res_index = int(line[22:26].strip())
                residues[res_index] = residues.get(res_index, []) + [line.strip()]
    return residues


def make_final_chain(pdb_file, domain_list, rv_data, outfile):
    """Merge selected domains and optional backbone substitution into one chain PDB."""
    keep_residues = {}
    substitute_residues = {}
    for domain in domain_list:
        for s, e in domain:
            for i in range(s, e + 1):
                keep_residues[i] = 1

    if rv_data is not None:
        for s, e in rv_data["domain"]:
            for i in range(s, e + 1):
                keep_residues[i] = 0
        substitute_residues = rv_data["substitute_residues"]

    with open(pdb_file) as handle, open(outfile, "w") as writer:
        for line in handle:
            if line.startswith("ATOM"):
                res_index = int(line[22:26].strip())
                atom_name = line[12:16].strip()
                chain_name = line[21]
                if res_index in substitute_residues:
                    if atom_name == "CA":
                        for sub_line in substitute_residues[res_index]:
                            writer.write(sub_line[:21] + chain_name + sub_line[22:] + "\n")
                elif res_index - 1 in keep_residues:
                    writer.write(line)
            else:
                writer.write(line)
