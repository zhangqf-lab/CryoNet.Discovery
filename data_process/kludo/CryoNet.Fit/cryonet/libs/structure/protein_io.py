#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compatibility helpers between CryoNet ProteinChain/Complex and array Protein.

The build pipeline still uses the lightweight ``cryonet.np.protein.Protein``
array object in several scoring and slicing paths. This module keeps those
legacy APIs inside the structure package while delegating structure IO and
atom37 construction to ``ProteinChain`` and ``ProteinComplex`` wherever their
built-in interfaces already cover the operation.
"""

from __future__ import annotations

import os
import tempfile
from typing import Mapping, Optional

import numpy as np

from cryonet.np import protein, residue_constants
from cryonet.libs.structure.protein_chain import ProteinChain
from cryonet.libs.structure.protein_complex import ProteinComplex


def _color(text, color=None):
    return str(text)


_w = _color

restype_1to3 = residue_constants.restype_1to3
restype_3to1 = residue_constants.restype_3to1
restypes_with_x = residue_constants.restypes_with_x
restype_order_with_x = residue_constants.restype_order_with_x


def aatype2seq(aatype: np.ndarray, molecular_type="protein"):
    """Convert an aatype array to a sequence string."""
    if molecular_type == "protein":
        alphabet = residue_constants.restypes_with_x
    else:
        alphabet = residue_constants.nuctypes_with_x

    if aatype.ndim == 1:
        return "".join([alphabet[int(d)] for d in aatype])
    if aatype.ndim == 2:
        return "".join([alphabet[int(d)] for d in aatype.argmax(1)])
    raise RuntimeError(f"aatype.ndim = {aatype.ndim}")


def seq2aatype(seq: str, molecular_type="protein"):
    """Convert a sequence string to aatype indices."""
    if molecular_type == "protein":
        order = residue_constants.restype_order_with_x
    else:
        order = residue_constants.nuctype_order_with_x
    return np.array([order.get(r.upper(), order["X"]) for r in seq])


def write_pdb_seq(sequence: str, chain_id: str, molecular_type="protein"):
    """Write a SEQRES block for one chain."""
    assert molecular_type in ("protein", "RNA", "DNA")
    seq_len = len(sequence)
    assert seq_len <= 9999

    seqres_lines = []
    for row_idx, start_idx in enumerate(range(0, seq_len, 13)):
        seq_1 = sequence[start_idx:start_idx + 13]
        if molecular_type == "protein":
            seq_3 = [restype_1to3.get(res, "UNK") for res in seq_1]
        elif molecular_type == "RNA":
            seq_3 = ["  " + res for res in seq_1]
        else:
            seq_3 = [" D" + res for res in seq_1]
        seqres_lines.append(
            f"SEQRES {row_idx + 1:3d}{chain_id:>2s} {seq_len:4d}  {' '.join(seq_3)}"
        )
    return seqres_lines


def read_pdb_seq(pdb_file: str):
    """Read SEQRES records as a chain-name-to-sequence dict."""
    seq_dict = {}
    seq_len_dict = {}
    with open(pdb_file) as handle:
        for line in handle:
            if not line.startswith("SEQRES "):
                continue
            chain_id = line[10:12].strip()
            seq_len = int(line[13:17].strip())
            res_list = line[19:].strip().split()
            if not res_list:
                continue
            if len(res_list[0]) == 3:
                res_list = [restype_3to1.get(res, "X") for res in res_list]
            elif len(res_list[0]) == 2:
                res_list = [res[-1] for res in res_list]
            seq_dict[chain_id] = seq_dict.get(chain_id, "") + "".join(res_list)
            seq_len_dict[chain_id] = seq_len

    for chain_id, seq_len in seq_len_dict.items():
        if seq_len != len(seq_dict[chain_id]):
            print(
                f"Warning: expect same length for chain {chain_id}, "
                f"but got {seq_len} and {len(seq_dict[chain_id])}"
            )
    return seq_dict


def read_pdb_atom_line(atom_line: str):
    """Parse one ATOM line from a PDB file."""
    if len(atom_line) > 78:
        atom_line = atom_line.strip()
    assert atom_line.startswith("ATOM")
    atom_idx = atom_line[6:11].strip()
    atom_name = atom_line[12:16].strip()
    restype = atom_line[17:20].strip()
    chain = atom_line[20:22].strip()
    res_index = atom_line[22:26].strip()
    x = float(atom_line[30:38].strip())
    y = float(atom_line[38:46].strip())
    z = float(atom_line[46:54].strip())
    occ = float(atom_line[54:60].strip())
    temp = float(atom_line[60:66].strip())
    return [atom_idx, atom_name, restype, chain, res_index, x, y, z, occ, temp]


def _check_seq(ch_full_seq, ch_aatype, ch_residx, molecular_type):
    alphabet = (
        residue_constants.restypes_with_x
        if molecular_type == "protein"
        else residue_constants.nuctypes_with_x
    )
    for res_aatype, res_residx in zip(ch_aatype, ch_residx):
        seq_idx = int(res_residx)
        if seq_idx < 0 or seq_idx >= len(ch_full_seq):
            print(
                _w(
                    "Warning: residue index out of range for full_seq "
                    f"({res_residx}); seq_len={len(ch_full_seq)}"
                )
            )
            continue
        fseq_res = ch_full_seq[seq_idx]
        aatype_res = alphabet[int(res_aatype)]
        if fseq_res != aatype_res:
            print(
                _w(
                    "Warning: different sequence for full_seq and aatype "
                    f"({res_residx}): {fseq_res} -- {aatype_res}"
                )
            )


def _chain_seq_from_dict(seq_dict: Mapping, chain_idx: int):
    chain_seq = seq_dict.get(chain_idx)
    if chain_seq is None:
        chain_seq = seq_dict[protein.encode_chain_id(chain_idx).strip()]
    return chain_seq


def _positions_for_chain(atom_positions: np.ndarray, atom_mask: np.ndarray) -> np.ndarray:
    positions = np.array(atom_positions, copy=True)
    mask = np.asarray(atom_mask).astype(bool)
    positions[~mask] = np.nan
    return positions


def _protein_chain_from_arrays(
    *,
    atom_positions: np.ndarray,
    atom_mask: np.ndarray,
    aatype: np.ndarray,
    residue_index: np.ndarray,
    chain_id: str,
    b_factors: Optional[np.ndarray] = None,
    sequence: Optional[str] = None,
    entity_id: Optional[int] = None,
) -> ProteinChain:
    if sequence is None:
        sequence = aatype2seq(np.asarray(aatype), "protein")
    confidence = np.ones(len(sequence), dtype=np.float32)
    if b_factors is not None and len(b_factors) == len(sequence):
        if b_factors.ndim == 2 and b_factors.shape[1] > 1:
            confidence = np.asarray(b_factors[:, 1], dtype=np.float32)
        elif b_factors.ndim == 1:
            confidence = np.asarray(b_factors, dtype=np.float32)

    return ProteinChain.from_atom37(
        _positions_for_chain(atom_positions, atom_mask),
        sequence=sequence,
        sequence_fragment=sequence,
        chain_id=chain_id,
        entity_id=entity_id,
        residue_index=np.asarray(residue_index, dtype=np.int64),
        residue_type=np.asarray(aatype, dtype=np.int64),
        confidence=confidence,
    )


def array_protein_to_complex(prot: protein.Protein) -> ProteinComplex:
    """Convert a cryonet.np Protein array object to ProteinComplex."""
    chains = []
    chain_list = sorted(list(set(prot.chain_index.tolist())))
    for entity_id, ch_idx in enumerate(chain_list):
        mask = prot.chain_index == ch_idx
        chains.append(
            _protein_chain_from_arrays(
                atom_positions=prot.atom_positions[mask],
                atom_mask=prot.atom_mask[mask],
                aatype=prot.aatype[mask],
                residue_index=prot.residue_index[mask],
                chain_id=protein.encode_chain_id(int(ch_idx)).strip(),
                b_factors=prot.b_factors[mask] if prot.b_factors is not None else None,
                entity_id=entity_id,
            )
        )
    return ProteinComplex.from_chains(chains)


def complex_to_array_protein(
    pc: ProteinComplex,
    *,
    mode: str = "full",
    molecular_type: str = "protein",
) -> protein.Protein:
    """Convert ProteinComplex to the lightweight array Protein object."""
    assert mode in ("full", "observed", "internal")
    assert molecular_type == "protein", "ProteinComplex currently supports protein chains"

    aatype = []
    atom_positions = []
    atom_mask = []
    residue_index = []
    chain_index = []
    b_factors = []
    occupancies = []

    for fallback_chain_idx, chain in enumerate(pc.chain_iter()):
        observed = np.asarray(chain.atom37_mask).astype(bool).any(axis=1)
        if mode == "observed":
            keep = observed
        elif mode == "internal":
            keep = np.zeros_like(observed, dtype=bool)
            if observed.any():
                observed_idx = np.where(observed)[0]
                keep[observed_idx[0]:observed_idx[-1] + 1] = True
        else:
            keep = np.ones(len(chain.sequence), dtype=bool)

        if not keep.any():
            continue

        try:
            ch_idx = protein.decode_chain_id(chain.chain_id)
        except Exception:
            ch_idx = fallback_chain_idx

        ch_seq = np.asarray(list(chain.sequence))[keep]
        ch_aatype = seq2aatype("".join(ch_seq), molecular_type)
        ch_mask = np.asarray(chain.atom37_mask[keep]).astype(np.int32)
        ch_pos = np.nan_to_num(np.asarray(chain.atom37_positions[keep]), nan=0.0)
        ch_b = np.repeat(np.asarray(chain.confidence[keep])[:, None], ch_mask.shape[1], axis=1)

        aatype.append(ch_aatype)
        atom_positions.append(ch_pos)
        atom_mask.append(ch_mask)
        residue_index.append(np.asarray(chain.residue_index[keep], dtype=np.int64))
        chain_index.append(np.full(ch_aatype.shape[0], ch_idx, dtype=np.int64))
        b_factors.append(ch_b)
        occupancies.append(ch_mask.astype(np.float32))

    if not aatype:
        atom_num = residue_constants.atom_type_num
        return protein.Protein(
            np.zeros([0, atom_num, 3], dtype=np.float32),
            np.zeros([0], dtype=np.int64),
            np.zeros([0, atom_num], dtype=np.int32),
            np.zeros([0], dtype=np.int64),
            np.zeros([0], dtype=np.int64),
            np.zeros([0, atom_num], dtype=np.float32),
            np.zeros([0, atom_num], dtype=np.float32),
            molecular_type,
        )

    return protein.Protein(
        np.concatenate(atom_positions, axis=0),
        np.concatenate(aatype, axis=0),
        np.concatenate(atom_mask, axis=0),
        np.concatenate(residue_index, axis=0),
        np.concatenate(chain_index, axis=0),
        np.concatenate(b_factors, axis=0),
        np.concatenate(occupancies, axis=0),
        molecular_type,
    )


def fill_protein_to_nongapped(prot, seq_dict, full_padding=False):
    """Fill gaps in a Protein object with zero-mask residues via ProteinChain."""
    if prot.molecular_type != "protein":
        return _fill_array_protein_to_nongapped(prot, seq_dict, full_padding=full_padding)

    chains = []
    chain_list = sorted(list(set(prot.chain_index.tolist())))
    for entity_id, ch_idx in enumerate(chain_list):
        chain_seq = _chain_seq_from_dict(seq_dict, int(ch_idx))
        chain_mask = prot.chain_index == ch_idx
        prot_aatype = prot.aatype[chain_mask]
        prot_atom_positions = prot.atom_positions[chain_mask]
        prot_atom_mask = prot.atom_mask[chain_mask]
        prot_residue_index = prot.residue_index[chain_mask]
        prot_b_factors = prot.b_factors[chain_mask]

        if prot.occupancies is None:
            prot_occupancies = np.zeros_like(prot_b_factors)
        else:
            prot_occupancies = prot.occupancies[chain_mask]

        if len(prot_residue_index) == 0:
            continue

        residue_to_idx = {int(res_idx): idx for idx, res_idx in enumerate(prot_residue_index)}
        if full_padding:
            target_residue_indices = np.arange(1, len(chain_seq) + 1, dtype=np.int64)
        else:
            start = int(prot_residue_index[0])
            end = int(prot_residue_index[-1])
            target_residue_indices = np.arange(start, end + 1, dtype=np.int64)

        atom_num = residue_constants.atom_type_num
        ch_aatype = []
        ch_positions = []
        ch_mask_out = []
        ch_b_factors = []
        ch_occupancies = []
        ch_seq = []

        for res_idx in target_residue_indices:
            seq_res = chain_seq[int(res_idx) - 1]
            obs_idx = residue_to_idx.get(int(res_idx))
            if obs_idx is None:
                ch_aatype.append(
                    residue_constants.restype_order_with_x.get(
                        seq_res.upper(),
                        residue_constants.restype_order_with_x["X"],
                    )
                )
                ch_positions.append(np.zeros([atom_num, 3], dtype=np.float32))
                ch_mask_out.append(np.zeros([atom_num], dtype=np.int32))
                ch_b_factors.append(np.zeros([atom_num], dtype=np.float32))
                ch_occupancies.append(np.zeros([atom_num], dtype=np.float32))
            else:
                obs_res = residue_constants.restypes_with_x[int(prot_aatype[obs_idx])]
                assert obs_res == seq_res, (
                    f"Expect same aatype, but got {obs_res} and "
                    f"{seq_res} in res_idx ({res_idx})"
                )
                ch_aatype.append(prot_aatype[obs_idx])
                ch_positions.append(prot_atom_positions[obs_idx])
                ch_mask_out.append(prot_atom_mask[obs_idx])
                ch_b_factors.append(prot_b_factors[obs_idx])
                ch_occupancies.append(prot_occupancies[obs_idx])
            ch_seq.append(seq_res)

        chains.append(
            _protein_chain_from_arrays(
                atom_positions=np.stack(ch_positions),
                atom_mask=np.stack(ch_mask_out),
                aatype=np.asarray(ch_aatype, dtype=np.int64),
                residue_index=target_residue_indices,
                chain_id=protein.encode_chain_id(int(ch_idx)).strip(),
                b_factors=np.stack(ch_b_factors),
                sequence="".join(ch_seq),
                entity_id=entity_id,
            )
        )

    if not chains:
        return prot

    filled = complex_to_array_protein(ProteinComplex.from_chains(chains), mode="full")
    return protein.from_protein(filled, occupancies=filled.occupancies)


def _fill_array_protein_to_nongapped(prot, seq_dict, full_padding=False):
    """Fallback for non-protein molecular types not represented by ProteinChain."""
    alphabet = (
        residue_constants.restypes_with_x
        if prot.molecular_type == "protein"
        else residue_constants.nuctypes_with_x
    )
    atom_num = (
        residue_constants.atom_type_num
        if prot.molecular_type == "protein"
        else residue_constants.na_atom_type_num
    )

    aatype, atom_positions, atom_mask, residue_index = [], [], [], []
    chain_index, b_factors, occupancies = [], [], []
    chain_list = sorted(list(set(prot.chain_index.tolist())))

    if prot.occupancies is None:
        prot = protein.from_protein(prot, occupancies=np.zeros_like(prot.b_factors))

    last_size = 0
    for ch_idx in chain_list:
        chain_seq = _chain_seq_from_dict(seq_dict, int(ch_idx))

        chain_mask = prot.chain_index == ch_idx
        prot_aatype = prot.aatype[chain_mask]
        prot_atom_positions = prot.atom_positions[chain_mask]
        prot_atom_mask = prot.atom_mask[chain_mask]
        prot_residue_index = prot.residue_index[chain_mask]
        prot_chain_index = prot.chain_index[chain_mask]
        prot_b_factors = prot.b_factors[chain_mask]
        prot_occupancies = prot.occupancies[chain_mask]

        def fill_a_res(res_idx):
            aatype.append(alphabet.index(chain_seq[res_idx - 1]))
            atom_positions.append(np.zeros([atom_num, 3]))
            atom_mask.append(np.zeros([atom_num]))
            residue_index.append(res_idx)
            chain_index.append(ch_idx)
            b_factors.append(np.zeros([atom_num]))
            occupancies.append(np.zeros([atom_num]))

        if full_padding:
            for res_idx in range(1, int(prot_residue_index[0])):
                fill_a_res(res_idx)

        for aa, pos, mask, res_idx, ch_idx_, b_fac, occ in zip(
            prot_aatype,
            prot_atom_positions,
            prot_atom_mask,
            prot_residue_index,
            prot_chain_index,
            prot_b_factors,
            prot_occupancies,
        ):
            restype = alphabet[int(aa)]
            assert restype == chain_seq[int(res_idx) - 1], (
                f"Expect same aatype, but got {restype} and "
                f"{chain_seq[int(res_idx) - 1]} in res_idx ({res_idx})"
            )
            if residue_index:
                for res_idx_ in range(int(residue_index[-1]) + 1, int(res_idx)):
                    fill_a_res(res_idx_)
            aatype.append(aa)
            atom_positions.append(pos)
            atom_mask.append(mask)
            residue_index.append(res_idx)
            chain_index.append(ch_idx_)
            b_factors.append(b_fac)
            occupancies.append(occ)

        if full_padding:
            for res_idx in range(int(residue_index[-1]) + 1, len(chain_seq) + 1):
                fill_a_res(res_idx)
            assert len(atom_positions) - last_size == len(chain_seq), (
                f"Expect same length, but got {len(atom_positions) - last_size} "
                f"and {len(chain_seq)} in chain {protein.decode_chain_id(ch_idx)}"
            )
            last_size = len(atom_positions)

    return protein.Protein(
        np.stack(atom_positions),
        np.array(aatype),
        np.stack(atom_mask),
        np.array(residue_index),
        np.array(chain_index),
        np.stack(b_factors),
        np.stack(occupancies),
        prot.molecular_type,
    )


def read_pdb(pdbfile, padding=False, full_padding=False, molecular_type=None):
    """Read a PDB/CIF file as a lightweight array Protein object."""
    molecular_type = molecular_type or "protein"
    if molecular_type != "protein":
        prot = protein.from_pdb_string(open(pdbfile).read(), molecular_type=molecular_type)
        chidx2seq = read_pdb_seq(pdbfile)
        if padding or full_padding:
            assert chidx2seq, f"Expect SEQRES in {pdbfile} with padding mode"
            prot = fill_protein_to_nongapped(prot, chidx2seq, full_padding=full_padding)
        return prot

    if padding or full_padding:
        chidx2seq = read_pdb_seq(pdbfile)
        assert chidx2seq, f"Expect SEQRES in {pdbfile} with padding mode"
        mode = "full" if full_padding else "internal"
    else:
        mode = "observed"

    pc = ProteinComplex.from_file(str(pdbfile))
    return complex_to_array_protein(pc, mode=mode, molecular_type=molecular_type)


def _seqres_lines_for_full_seq(full_seq, asym_id, aatype, residue_index, molecular_type):
    seqres_lines = []
    if full_seq is None:
        return seqres_lines

    assert isinstance(full_seq, (str, dict))
    if isinstance(full_seq, str):
        assert len(set(asym_id.tolist())) == 1
        _check_seq(full_seq, aatype, residue_index, molecular_type)
        return write_pdb_seq(
            full_seq, protein.encode_chain_id(int(asym_id[0])), molecular_type
        )

    ch_idxs = []
    for ch_key in sorted(full_seq.keys()):
        if isinstance(ch_key, (int, np.integer)):
            ch_idxs.append(int(ch_key))
        elif isinstance(ch_key, str):
            ch_idxs.append(protein.decode_chain_id(ch_key))
    refine_ind = min(ch_idxs) != 0 if ch_idxs else False

    for ch_key in sorted(full_seq.keys()):
        if isinstance(ch_key, (int, np.integer)):
            ch_idx = int(ch_key) - 1 if refine_ind else int(ch_key)
        elif isinstance(ch_key, str):
            ch_idx = protein.decode_chain_id(ch_key) - 1 if refine_ind else protein.decode_chain_id(ch_key)
        else:
            raise RuntimeError(f"Wrong chain index: {ch_key}")
        mask = ch_idx == asym_id
        if mask.sum() > 0:
            _check_seq(full_seq[ch_key], aatype[mask], residue_index[mask], molecular_type)
        seqres_lines += write_pdb_seq(
            full_seq[ch_key], protein.encode_chain_id(ch_idx), molecular_type
        )
    return seqres_lines


def save_as_pdb(
    aatype,
    residue_index,
    atom_positions,
    atom_position_mask,
    out_file,
    b_factors=None,
    asym_id=None,
    full_seq=None,
    occupancies=None,
    ss_coding=(1, 2, 3),
    write_ss=False,
    write_ss_list=False,
    gap_ter_threshold=600,
    molecular_type="protein",
    sse_str="",
    remark_lines=None,
):
    """Save atom arrays as a PDB file. residue_index is zero-based."""
    assert molecular_type in ("protein", "RNA", "DNA")

    if aatype.shape[0] == 1:
        aatype = aatype[0]
    if aatype.ndim == 2:
        aatype = aatype.argmax(1)
    if residue_index.shape[0] == 1:
        residue_index = residue_index[0]

    if b_factors is None:
        b_factors = np.zeros_like(atom_position_mask)
    if asym_id is None:
        asym_id = np.zeros_like(aatype)
    elif asym_id.shape[0] == 1:
        asym_id = asym_id[0]
    asym_id = asym_id.astype(np.int32) - int(np.min(asym_id))

    seqres_lines = _seqres_lines_for_full_seq(
        full_seq, asym_id, aatype, residue_index, molecular_type
    )
    seqres = "\n".join(seqres_lines) + "\n" if seqres_lines else ""
    remark = ""
    if remark_lines is not None:
        for line in remark_lines:
            remark += "REMARK   3 " + line.rstrip() + "\n"

    unrelaxed_protein = protein.Protein(
        atom_positions,
        aatype,
        atom_position_mask,
        residue_index + 1,
        asym_id,
        b_factors,
        occupancies,
        molecular_type,
        sse_str,
    )
    pdb_str = remark + seqres + protein.to_pdb(
        unrelaxed_protein, gap_ter_threshold=gap_ter_threshold
    )
    with open(out_file, "w") as handle:
        print(pdb_str, file=handle)


def save_prot_as_pdb(
    prot: protein.Protein,
    out_file,
    full_seq=None,
    ss_coding=(1, 2, 3),
    write_ss=False,
    write_ss_list=False,
    gap_ter_threshold=600,
    remark_lines=None,
):
    """Save a lightweight array Protein object as PDB."""
    save_as_pdb(
        prot.aatype,
        prot.residue_index - 1,
        prot.atom_positions,
        prot.atom_mask,
        out_file,
        prot.b_factors,
        prot.chain_index,
        full_seq,
        prot.occupancies,
        ss_coding,
        write_ss,
        write_ss_list,
        gap_ter_threshold,
        prot.molecular_type,
        prot.sse_str,
        remark_lines,
    )


def read_gapped_pdb(pdbfile: str, min_prot_size: int = 1, full_padding: bool = True):
    """Read fragmented PDB chains as a list of Protein fragments."""
    seq_dict = read_pdb_seq(pdbfile)
    assert seq_dict, f"Expect SEQRES in {pdbfile}"

    atom_lines = []
    prot_frags = []
    last_chain_idx = None

    def add_new_frag():
        nonlocal atom_lines, last_chain_idx
        if len(atom_lines) >= min_prot_size:
            chain = last_chain_idx
            seqres = "\n".join(write_pdb_seq(seq_dict[chain], chain)) + "\n"
            with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as handle:
                tmp_path = handle.name
                handle.write(seqres)
                handle.write("".join(atom_lines))
                handle.write("TER\n")
            try:
                prot = read_pdb(tmp_path, padding=True, full_padding=full_padding)
                prot_frags.append(prot)
            finally:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        atom_lines = []
        last_chain_idx = None

    with open(pdbfile) as handle:
        for line in handle:
            if line.startswith("ATOM"):
                _, _, restype, chain, res_index, *_ = read_pdb_atom_line(line)
                res_index = int(res_index)
                seqres_aa = seq_dict[chain][res_index - 1]
                if restype not in restype_3to1:
                    continue
                if seqres_aa != restype_3to1[restype]:
                    print(
                        _w(
                            "Warning: different sequence for residue and SEQRES "
                            f"({chain}, {res_index}): {restype_3to1[restype]} -- "
                            f"{seqres_aa}, {pdbfile}"
                        )
                    )
                if last_chain_idx is not None and last_chain_idx != chain:
                    add_new_frag()
                atom_lines.append(line)
                last_chain_idx = chain
            elif line.startswith("TER"):
                add_new_frag()
    add_new_frag()
    return prot_frags
