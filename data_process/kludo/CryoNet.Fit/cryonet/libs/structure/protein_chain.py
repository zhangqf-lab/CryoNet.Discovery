from __future__ import annotations

import io
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Sequence, TypeVar, Union, Tuple

import biotite.structure as bs
import numpy as np
import torch
from Bio.Data import PDBData
from biotite.database import rcsb
# from biotite.structure.io.npz import NpzFile
from biotite.structure.io.pdb import PDBFile
from scipy.spatial.distance import pdist, squareform
from torch import Tensor
from copy import deepcopy
from tempfile import NamedTemporaryFile

from cryonet.utils import tensor_utils
from cryonet.np import residue_constants as RC
from cryonet.libs.structure.misc import slice_python_object_as_numpy
from cryonet.libs.structure.affine3d import Affine3D
from cryonet.libs.structure.aligner import Aligner
from cryonet.libs.structure.boxes3d import Boxes
from cryonet.libs.structure.normalize_coordinates import (
    apply_frame_to_coords,
    apply_frame_to_coords2,
    get_protein_normalization_frame,
    normalize_coordinates,
)
from cryonet.libs.structure.biotite_compat import read_cif_structure, read_pdb_structure
from cryonet.libs.density.density import DensityInfo, mol_atom_density
from cryonet import config as cfg

CHAIN_BREAK_STR = "|"


def _import_pdbx():
    from cryonet.libs.structure.biotite_compat import _import_pdbx as import_pdbx

    return import_pdbx()


def _set_pdb_structure(pdb_file: PDBFile, atom_array, sequence=None, ids=None):
    try:
        pdb_file.set_structure(atom_array, sequence=sequence, ids=ids)
    except TypeError:
        pdb_file.set_structure(atom_array)

three2one = {'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L', 'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R', 'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'}
atom_types = [
    "N",
    "CA",
    "C",
    "CB",
    "O",
    "CG",
    "CG1",
    "CG2",
    "OG",
    "OG1",
    "SG",
    "CD",
    "CD1",
    "CD2",
    "ND1",
    "ND2",
    "OD1",
    "OD2",
    "SD",
    "CE",
    "CE1",
    "CE2",
    "CE3",
    "NE",
    "NE1",
    "NE2",
    "OE1",
    "OE2",
    "CH2",
    "NH1",
    "NH2",
    "OH",
    "CZ",
    "CZ2",
    "CZ3",
    "NZ",
    "OXT",
]
atom_types_set=set(atom_types)
res_types_set=set(three2one.keys()) | {"UNK"}
res_types_list = list(three2one.keys())
res_types_dict = {res_types_list[i]: i for i in range(len(res_types_list))}
restype_name_to_atom14_names = {
    "ALA": ["N", "CA", "C", "O", "CB", "", "", "", "", "", "", "", "", ""],
    "ARG": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG",
        "CD",
        "NE",
        "CZ",
        "NH1",
        "NH2",
    ],
    "ASN": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG",
        "OD1",
        "ND2",
    ],
    "ASP": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG",
        "OD1",
        "OD2",
    ],
    "CYS": ["N", "CA", "C", "O", "CB", "SG", "", "", "", "", "", "", "", ""],
    "GLN": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG",
        "CD",
        "OE1",
        "NE2",
    ],
    "GLU": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG",
        "CD",
        "OE1",
        "OE2",
    ],
    "GLY": ["N", "CA", "C", "O", "", "", "", "", "", "", "", "", "", ""],
    "HIS": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG",
        "ND1",
        "CD2",
        "CE1",
        "NE2",
    ],
    "ILE": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG1",
        "CG2",
        "CD1",
    ],
    "LEU": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG",
        "CD1",
        "CD2",
    ],
    "LYS": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG",
        "CD",
        "CE",
        "NZ",
    ],
    "MET": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG",
        "SD",
        "CE",
    ],
    "PHE": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG",
        "CD1",
        "CD2",
        "CE1",
        "CE2",
        "CZ",
    ],
    "PRO": ["N", "CA", "C", "O", "CB", "CG", "CD",],
    "SER": ["N", "CA", "C", "O", "CB", "OG", ],
    "THR": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "OG1",
        "CG2",
    ],
    "TRP": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG",
        "CD1",
        "CD2",
        "NE1",
        "CE2",
        "CE3",
        "CZ2",
        "CZ3",
        "CH2",
    ],
    "TYR": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG",
        "CD1",
        "CD2",
        "CE1",
        "CE2",
        "CZ",
        "OH",
    ],
    "VAL": [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG1",
        "CG2",
    ],
    "UNK": atom_types,
}


CHAIN_ID_CONST = "A"


ArrayOrTensor = TypeVar("ArrayOrTensor", np.ndarray, Tensor)
PathLike = Union[str, Path]
PathOrBuffer = Union[PathLike, io.StringIO]


def _require_blob_dependencies():
    try:
        import brotli
        import msgpack
        import msgpack_numpy
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "ProteinChain blob serialization requires optional dependencies "
            "`brotli`, `msgpack` and `msgpack-numpy`."
        ) from exc
    msgpack_numpy.patch()
    return brotli, msgpack


FALLBACK_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def _resolve_atom_chain_id(chain_id: str | None, chain_record: int) -> str:
    chain_ids = [part for part in str(chain_id or "").split(CHAIN_BREAK_STR) if part != ""]
    if chain_record < len(chain_ids):
        return chain_ids[chain_record]
    if len(chain_ids) == 1:
        return chain_ids[0]
    if chain_record < len(FALLBACK_CHAIN_IDS):
        return FALLBACK_CHAIN_IDS[chain_record]
    return f"C{chain_record + 1}"


def index_by_atom_name(
    atom37: ArrayOrTensor, atom_names: str | list[str], dim: int = -2
) -> ArrayOrTensor:
    squeeze = False
    if isinstance(atom_names, str):
        atom_names = [atom_names]
        squeeze = True
    indices = [RC.atom_order[atom_name] for atom_name in atom_names]
    dim = dim % atom37.ndim
    index = tuple(slice(None) if dim != i else indices for i in range(atom37.ndim))
    result = atom37[index]  # type: ignore
    if squeeze:
        result = result.squeeze(dim)
    return result


def infer_CB(C, N, Ca, L: float = 1.522, A: float = 1.927, D: float = -2.143):
    """
    Inspired by a util in trDesign:
    https://github.com/gjoni/trDesign/blob/f2d5930b472e77bfacc2f437b3966e7a708a8d37/02-GD/utils.py#L92

    input:  3 coords (a,b,c), (L)ength, (A)ngle, and (D)ihedral
    output: 4th coord
    """
    norm = lambda x: x / np.sqrt(np.square(x).sum(-1, keepdims=True) + 1e-8)
    with np.errstate(invalid="ignore"):  # inf - inf = nan is ok here
        vec_bc = N - Ca
        vec_ba = N - C
    bc = norm(vec_bc)
    n = norm(np.cross(vec_ba, bc))
    m = [bc, np.cross(n, bc), n]
    d = [L * np.cos(A), L * np.sin(A) * np.cos(D), -L * np.sin(A) * np.sin(D)]
    return Ca + sum([m * d for m, d in zip(m, d)])


class AtomIndexer:
    def __init__(self, structure: ProteinChain, property: str, dim: int):
        self.structure = structure
        self.property = property
        self.dim = dim

    def __getitem__(self, atom_names: str | list[str]) -> np.ndarray:
        return index_by_atom_name(
            getattr(self.structure, self.property), atom_names, self.dim
        )


def get_rc_tensor(rc_np, aatype):
    return torch.tensor(rc_np, device=aatype.device)[aatype]

def atom14_to_atom37(
    atom14_data: torch.Tensor,  # (*, N, 14, ...)
    aatype: torch.Tensor # (*, N)
) -> Tuple:    # (*, N, 37, ...)
    """Convert atom14 to atom37 representation."""
    idx_atom37_to_atom14 = get_rc_tensor(RC.RESTYPE_ATOM37_TO_ATOM14, aatype).long()
    no_batch_dims = len(aatype.shape) - 1
    atom37_data = tensor_utils.batched_gather(
        atom14_data, 
        idx_atom37_to_atom14, 
        dim=no_batch_dims + 1, 
        no_batch_dims=no_batch_dims + 1
    )
    atom37_mask = get_rc_tensor(RC.RESTYPE_ATOM37_MASK, aatype) 
    if len(atom14_data.shape) == no_batch_dims + 2:
        atom37_data *= atom37_mask
    elif len(atom14_data.shape) == no_batch_dims + 3:
        atom37_data *= atom37_mask[..., None].to(dtype=atom37_data.dtype)
    else:
        raise ValueError("Incorrectly shaped data")
    return atom37_data, atom37_mask


@dataclass
class ProteinChain:
    """Dataclass with atom37 representation of a single protein chain."""

    id: str
    sequence: str
    sequence_fragment: str 
    chain_id: str  # author chain id
    entity_id: int | None
    residue_index: np.ndarray
    residue_type: np.ndarray
    insertion_code: np.ndarray
    atom37_positions: np.ndarray
    atom37_mask: np.ndarray
    confidence: np.ndarray
    chain_id_prev: str = ''   # prev name
    cc: float = 0.0


    def __post_init__(self):
        # self.atom37_mask = self.atom37_mask.astype(bool)
        assert self.atom37_positions.shape[0] == len(self.sequence), (
            self.atom37_positions.shape,
            len(self.sequence),
        )
        assert self.atom37_mask.shape[0] == len(self.sequence), (
            self.atom37_mask.shape,
            len(self.sequence),
        )
        assert self.residue_index.shape[0] == len(self.sequence), (
            self.residue_index.shape,
            len(self.sequence),
        )
        assert self.residue_type.shape[0] == len(self.sequence), (
            self.residue_type.shape,
            len(self.sequence),
        )
        assert self.insertion_code.shape[0] == len(self.sequence), (
            self.insertion_code.shape,
            len(self.sequence),
        )
        assert self.confidence.shape[0] == len(self.sequence), (
            self.confidence.shape,
            len(self.sequence),
        )

        if not self.chain_id_prev:  # 如果 chain_id_prev 没有显式传入
            self.chain_id_prev = self.chain_id
    
    def __repr__(self):
        """Print ProteinComplex object as .metadata"""
        # s = self.size
        info =  f"sequence num:  {len(self.sequence)} "
        info += f"chain_id: {self.chain_id} "
        info += f"chain_id_prev: {self.chain_id_prev} "
        info += f"cc: {self.cc} "
        return info

    @cached_property
    def atoms(self) -> AtomIndexer:
        return AtomIndexer(self, property="atom37_positions", dim=-2)

    @cached_property
    def atom_mask(self) -> AtomIndexer:
        return AtomIndexer(self, property="atom37_mask", dim=-1)

    @cached_property
    def atom_array(self) -> bs.AtomArray:
        if isinstance(self.atom37_positions, torch.Tensor):
            atoms = []
            chain_record = -1 ### modified by hz
            for res_name, res_idx, ins_code, positions, mask, conf in zip(
                self.sequence,
                self.residue_index,
                self.insertion_code,
                self.atom37_positions,
                self.atom37_mask,
                # self.atom37_mask.astype(bool),
                self.confidence,
            ):
                if res_idx == 1:
                    chain_record += 1
                # for i, pos in zip(np.where(mask)[0], positions[mask]):
                # breakpoint()
                mask = mask.int()
                for i, pos in zip(torch.where(mask)[0], positions[mask]):
                    atom = bs.Atom(
                        coord=pos,
                        # chain_id="A" if self.chain_id is None else self.chain_id,
                        chain_id=_resolve_atom_chain_id(self.chain_id, chain_record),
                        res_id=res_idx,
                        ins_code=ins_code,
                        res_name=RC.restype_1to3.get(res_name, "UNK"),
                        hetero=False,
                        atom_name=RC.atom_types[i],
                        element=RC.atom_types[i][0],
                        b_factor=conf,
                    )
                    if atom.atom_name  in atom_types_set and atom.res_name in res_types_set  \
                        and atom.atom_name  in restype_name_to_atom14_names.get(atom.res_name):
                        atoms.append(atom)
            return bs.array(atoms)
        else:
            atoms = []
            chain_record = -1 ### modified by hz
            for res_name, res_idx, ins_code, positions, mask, conf in zip(
                self.sequence,
                self.residue_index,
                self.insertion_code,
                self.atom37_positions,
                self.atom37_mask.astype(bool),
                self.confidence,
            ):
                if res_idx == 1:
                    chain_record += 1
                # try:
                #     self.chain_id.split('|')[chain_record]
                # except:
                #     print(self.chain_id)
                #     print(chain_record)
                #     print(self.chain_id.split('|'))
                #     breakpoint()
                for i, pos in zip(np.where(mask)[0], positions[mask]):
                    atom = bs.Atom(
                        coord=pos,
                        # chain_id="A" if self.chain_id is None else self.chain_id,
                        chain_id=_resolve_atom_chain_id(self.chain_id, chain_record),
                        res_id=res_idx,
                        ins_code=ins_code,
                        res_name=RC.restype_1to3.get(res_name, "UNK"),
                        hetero=False,
                        atom_name=RC.atom_types[i],
                        element=RC.atom_types[i][0],
                        b_factor=conf,
                    )
                    if atom.atom_name  in atom_types_set and atom.res_name in res_types_set  \
                        and atom.atom_name  in restype_name_to_atom14_names.get(atom.res_name):
                        atoms.append(atom)
            # print("atoms: ", len(atoms))
            
            if len(atoms) > 0:
                return bs.array(atoms)
            else:
                return None


    @cached_property
    def residue_index_no_insertions(self) -> np.ndarray:
        return self.residue_index + np.cumsum(self.insertion_code != "")

    @cached_property
    def atom_array_no_insertions(self) -> bs.AtomArray:
        atoms = []
        for res_idx, (res_name, positions, mask, conf) in enumerate(
            zip(
                self.sequence,
                self.atom37_positions,
                self.atom37_mask.astype(bool),
                self.confidence,
            )
        ):
            for i, pos in zip(np.where(mask)[0], positions[mask]):
                atom = bs.Atom(
                    coord=pos,
                    # hard coded to as we currently only support single chain structures
                    chain_id=CHAIN_ID_CONST,
                    res_id=res_idx + 1,
                    res_name=RC.restype_1to3.get(res_name, "UNK"),
                    hetero=False,
                    atom_name=RC.atom_types[i],
                    element=RC.atom_types[i][0],
                    b_factor=conf,
                )
                if atom.atom_name  in atom_types_set and atom.res_name in res_types_set  \
                    and atom.atom_name  in restype_name_to_atom14_names.get(atom.res_name):
                    atoms.append(atom)
        if len(atoms) > 0:
            return bs.array(atoms)
        else:
            return bs.AtomArray()

    def __getitem__(self, idx: int | list[int] | slice | np.ndarray):
        if isinstance(idx, int):
            idx = [idx]

        sequence = slice_python_object_as_numpy(self.sequence, idx)
        return replace(
            self,
            sequence=sequence,
            residue_index=self.residue_index[..., idx],
            residue_type=self.residue_type[..., idx],
            insertion_code=self.insertion_code[..., idx],
            atom37_positions=self.atom37_positions[..., idx, :, :],
            atom37_mask=self.atom37_mask[..., idx, :],
            confidence=self.confidence[..., idx],
        )

    def __len__(self):
        return len(self.sequence)

    def cbeta_contacts(self, distance_threshold: float = 8.0) -> np.ndarray:
        distance = self.pdist_CB
        contacts = (distance < distance_threshold).astype(np.int64)
        contacts[np.isnan(distance)] = -1
        contacts = squareform(contacts)
        np.fill_diagonal(contacts, -1)
        return contacts

    # def to_npz(self, path: PathOrBuffer):
    #     f = NpzFile()
    #     f.set_structure(self.atom_array)
    #     f.write(path)

    # def to_npz_string(self):
    #     f = NpzFile()
    #     f.set_structure(self.atom_array)
    #     buf = io.BytesIO()
    #     f.write(buf)
    #     return buf.getvalue()

    def to_fasta(self, path: PathOrBuffer, fragment: bool = False):
        with open(path, 'w') as f1:
            seq_g = ""
            chainID = self.chain_id
            if fragment:
                if self.sequence_fragment.strip() != "":
                    sequence_fragment = f">{filename}_{chainID}\n{self.sequence_fragment}\n"
                    seq_g += sequence_fragment
            else:
                if self.sequence.strip() != "":
                    sequence = f">{filename}_{chainID}\n{self.sequence}\n"
                    seq_g += sequence
            # chain.to_pdb(f"{tep_dir}/{filename}_{chainID}.pdb")
            f1.write(seq_g)

    def to_structure_encoder_inputs(
        self,
        should_normalize_coordinates: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        coords = torch.tensor(self.atom37_positions, dtype=torch.float32)
        plddt = torch.tensor(self.confidence, dtype=torch.float32)
        residue_index = torch.tensor(self.residue_index, dtype=torch.long)

        if should_normalize_coordinates:
            coords = normalize_coordinates(coords)
        return coords.unsqueeze(0), plddt.unsqueeze(0), residue_index.unsqueeze(0)

    def to_pdb(self, path: PathOrBuffer, include_insertions: bool = True):
        """Dssp works better w/o insertions."""
        f = PDBFile()

        if not include_insertions:
            # f.set_structure(self.atom_array_no_insertions, self.sequence)
            _set_pdb_structure(f, self.atom_array_no_insertions, sequence=self.sequence, ids=self.chain_id)
            f.write(path)

        else:
            # f.set_structure(self.atom_array, self.sequence)
            if self.atom_array is not None and len(self.atom_array)>0:
                _set_pdb_structure(f, self.atom_array, sequence=self.sequence, ids=self.chain_id)
                f.write(path)
            else:
                breakpoint()

    def to_cif(self, path: PathOrBuffer, include_insertions: bool = True):
        """
        Save the protein chain to a CIF file.
        
        Args:
            path: Path or buffer to write the CIF file to
            include_insertions: Whether to include insertion residues in the output
        """
        CIFFile, _, set_structure = _import_pdbx()
        f = CIFFile()

        if not include_insertions:
            # set_structure(f, self.atom_array_no_insertions, sequence=self.sequence, ids=self.chain_id)
            set_structure(f, self.atom_array_no_insertions)

            f.write(path)
        else:
            if self.atom_array is not None and len(self.atom_array) > 0:
                # set_structure(f, self.atom_array, sequence=self.sequence, ids=self.chain_id)
                set_structure(f, self.atom_array)
                f.write(path)
            else:
                breakpoint()


    def to_pdb_string(self, include_insertions: bool = True) -> str:
        buf = io.StringIO()
        self.to_pdb(buf, include_insertions=include_insertions)
        buf.seek(0)
        return buf.read()

    def get_ca_coords(self):
        return self.atom37_positions[..., 1, :]

    def to_density(self, full_atom=True, resolution=3.0, voxel_size=1.0, device='cpu', datatype="numpy"):
        atom_array = self.atom_array
        if atom_array is None or len(atom_array) == 0:
            return None

        atom_weight_dict = {
            'C':12.0,
            'N':14.0,
            'O':16.0,
            'S':32.0,
        }
        coords = []
        weight = []
        for atom in atom_array:
            coords.append(atom.coord)
            weight.append(atom_weight_dict.get(atom.element,14.0))
        coords = torch.from_numpy(np.array(coords))

        if isinstance(voxel_size, np.ndarray) or isinstance(voxel_size, torch.Tensor) or isinstance(voxel_size, tuple) or isinstance(voxel_size, list):
            voxel_size = voxel_size[0]

        coords = coords.to(device)
        density, offset = mol_atom_density(coords, weight, resolution, voxel_size, datatype=datatype)
        den = DensityInfo(density=density, offset=offset, apix=voxel_size, datatype=datatype, device=device)
        return den

    def to_boxes(self):
        ca = self.get_ca_coords()
        if type(ca) == np.ndarray:
            ca = torch.from_numpy(ca)
        valid_indices = ~torch.any(torch.isnan(ca), dim=1)
        ca = ca[valid_indices]
        bb=torch.cat([ca,ca],dim=1)
        boxes = Boxes(bb)
        boxes.set_classes(self.residue_type[valid_indices])
        boxes.set_poses(self.atom37_positions[valid_indices])
        boxes.set_path(np.arange(len(self.atom37_positions[valid_indices]))+1)
        boxes.set_res_nums(np.arange(len(self.atom37_positions[valid_indices]))+1)
        return boxes

    def state_dict(self, backbone_only=False):
        """This state dict is optimized for storage, so it turns things to fp16 whenever
        possible. Note that we also only support int32 residue indices, I'm hoping we don't
        need more than 2**32 residues..."""
        dct = {k: v for k, v in asdict(self).items()}
        for k, v in dct.items():
            if isinstance(v, np.ndarray):
                if v.dtype == np.int64:
                    dct[k] = v.astype(np.int32)
                elif v.dtype in (np.float64, np.float32):
                    dct[k] = v.astype(np.float16)
        if backbone_only:
            dct["atom37_mask"][:, 3:] = False
        dct["atom37_positions"] = dct["atom37_positions"][dct["atom37_mask"]]
        return dct

    def set_cc(self, cc):
        self.cc = cc

    def get_cc(self, den_exp):
        pchain_den_mol = self.to_density(full_atom=True, resolution=den_exp.resolution, voxel_size=den_exp.voxel_size, device='cpu', datatype="torch")
        if pchain_den_mol is None:
            self.set_cc(0.0)
            return 0.0
        cc = DensityInfo.get_cc(den_exp, pchain_den_mol)
        self.set_cc(cc.item())
        del pchain_den_mol
        return cc.item()

    def to_blob(self, backbone_only=False) -> bytes:
        brotli, msgpack = _require_blob_dependencies()
        return brotli.compress(msgpack.dumps(self.state_dict(backbone_only)))

    @classmethod
    def from_state_dict(cls, dct):
        atom37 = np.full((*dct["atom37_mask"].shape, 3), np.nan)
        atom37[dct["atom37_mask"]] = dct["atom37_positions"]
        dct["atom37_positions"] = atom37
        dct = {
            k: (v.astype(np.float32) if k in ["atom37_positions", "confidence"] else v)
            for k, v in dct.items()
        }
        return cls(**dct)

    @classmethod
    def from_blob(cls, input: Path | str | io.BytesIO | bytes):
        """NOTE: blob + sparse coding + brotli + fp16 reduces memory
        of chains from 52G/1M chains to 20G/1M chains, I think this is a good first
        shot at compressing and dumping chains to disk. I'm sure there's better ways."""
        if isinstance(input, (Path, str)):
            bytes = Path(input).read_bytes()
        elif isinstance(input, io.BytesIO):
            bytes = input.getvalue()
        else:
            bytes = input
        brotli, msgpack = _require_blob_dependencies()
        return cls.from_state_dict(msgpack.loads(brotli.decompress(bytes)))

    def dssp(self):
        from biotite.application.dssp import DsspApp

        dssp = DsspApp.annotate_sse(self.atom_array_no_insertions)
        full_dssp = np.full(len(self.sequence), "X", dtype="<U1")
        full_dssp[self.atom37_mask.any(-1)] = dssp
        return full_dssp

    def sasa(self):
        arr = self.atom_array_no_insertions
        sasa_per_atom = bs.sasa(arr)  # type: ignore
        # Sum per-atom SASA into residue "bins", with np.bincount.
        assert arr.res_id is not None
        assert np.array_equal(
            np.sort(np.unique(arr.res_id)), np.arange(1, arr.res_id.max() + 1)
        ), "SASA calculation expected contiguous res_ids in range(1, len(chain)+1)"
        # NOTE: arr.res_id is 1-indexed, but np.bincount returns a sum for bin 0, so we strip.
        sasa_per_residue = np.bincount(arr.res_id, weights=sasa_per_atom)[1:]
        assert len(sasa_per_residue) == len(self)
        return sasa_per_residue

    def align(
        self,
        target: ProteinChain,
        mobile_inds: list[int] | np.ndarray | None = None,
        target_inds: list[int] | np.ndarray | None = None,
        only_use_backbone: bool = False,
    ):
        """
        Aligns the current protein to the provided target.

        Args:
            target (ProteinChain): The target protein to align to.
            mobile_inds (list[int], np.ndarray, optional): The indices of the mobile atoms to align. These are NOT residue indices
            target_inds (list[int], np.ndarray, optional): The indices of the target atoms to align. These are NOT residue indices
            only_use_backbone (bool, optional): If True, only align the backbone atoms.
        """
        aligner = Aligner(
            self if mobile_inds is None else self[mobile_inds],
            target if target_inds is None else target[target_inds],
            only_use_backbone,
        )

        return aligner.apply(self)

    def rmsd(
        self,
        target: ProteinChain,
        also_check_reflection: bool = False,
        mobile_inds: list[int] | np.ndarray | None = None,
        target_inds: list[int] | np.ndarray | None = None,
        only_compute_backbone_rmsd: bool = False,
    ):
        """
        Compute the RMSD between this protein chain and another.

        Args:
            target (ProteinChain): The target (other) protein chain to compare to.
            also_check_reflection (bool, optional): If True, also check if the reflection of the mobile atoms has a lower RMSD.
            mobile_inds (list[int], optional): The indices of the mobile atoms to align. These are NOT residue indices
            target_inds (list[int], optional): The indices of the target atoms to align. These are NOT residue indices
            only_compute_backbone_rmsd (bool, optional): If True, only compute the RMSD of the backbone atoms.
        """
        if isinstance(target, bs.AtomArray):
            raise ValueError(
                "Support for bs.AtomArray removed, use "
                "ProteinChain.from_atomarry for ProteinChain."
            )
        aligner = Aligner(
            self if mobile_inds is None else self[mobile_inds],
            target if target_inds is None else target[target_inds],
            only_compute_backbone_rmsd,
        )
        avg_rmsd = aligner.rmsd

        if not also_check_reflection:
            return avg_rmsd

        aligner = Aligner(
            self if mobile_inds is None else self[mobile_inds],
            target if target_inds is None else target[target_inds],
            only_compute_backbone_rmsd,
            use_reflection=True,
        )
        avg_rmsd_neg = aligner.rmsd

        return min(avg_rmsd, avg_rmsd_neg)

    def lddt_ca(
        self,
        native: ProteinChain,
        mobile_inds: list[int] | np.ndarray | None = None,
        target_inds: list[int] | np.ndarray | None = None,
        **kwargs,
    ) -> float | np.ndarray:
        """Compute the LDDT between this protein chain and another.
        NOTE: LDDT IS NOT SYMMETRIC. The call should always be prediction.lddt_ca(native).

        Arguments:
            native (ProteinChain): The ground truth protein chain to compare to.
            mobile_inds (list[int], np.ndarray, optional): The indices of the mobile atoms to align. These are NOT residue indices
            target_inds (list[int], np.ndarray, optional): The indices of the target atoms to align. These are NOT residue indices

        Returns:
            float | np.ndarray: The LDDT score between the two protein chains, either
                a single float or per-residue LDDT scores if `per_residue` is True.
        """
        from cryonet.libs.structure.metrics import compute_lddt_ca

        lddt = compute_lddt_ca(
            torch.tensor(self.atom37_positions[mobile_inds]).unsqueeze(0),
            torch.tensor(native.atom37_positions[target_inds]).unsqueeze(0),
            torch.tensor(native.atom37_mask[mobile_inds]).unsqueeze(0),
            **kwargs,
        )
        return float(lddt) if lddt.numel() == 1 else lddt.numpy().flatten()

    @classmethod
    def from_atom37(
        cls,
        atom37_positions: np.ndarray | torch.Tensor,
        *,
        id: str | None = None,
        sequence: str | None = None,
        sequence_fragment: str | None = None,  ### 我加的
        chain_id: str | None = None,
        entity_id: int | None = None,
        residue_index: np.ndarray | torch.Tensor | None = None,
        residue_type: np.ndarray | torch.Tensor | None = None,
        insertion_code: np.ndarray | None = None,
        confidence: np.ndarray | torch.Tensor | None = None,
        cc: float = -1.0,
    ):
        if isinstance(atom37_positions, torch.Tensor):
            atom37_positions = atom37_positions.cpu().numpy()
            if atom37_positions.ndim == 4:
                if atom37_positions.shape[0] != 1:
                    raise ValueError(
                        f"Cannot handle batched inputs, atom37_positions has shape {atom37_positions.shape}"
                    )
                atom37_positions = atom37_positions[0]

        assert isinstance(atom37_positions, np.ndarray)
        seqlen = atom37_positions.shape[0]

        atom_mask = np.isfinite(atom37_positions).all(-1)

        if id is None:
            id = ""

        if sequence is None:
            sequence = "A" * seqlen

        # hz add
        if sequence_fragment is None:
            sequence_fragment = "A" * seqlen

        if chain_id is None:
            chain_id = "A"

        if residue_index is None:
            residue_index = np.arange(1, seqlen + 1)
        elif isinstance(residue_index, torch.Tensor):
            residue_index = residue_index.cpu().numpy()
            assert isinstance(residue_index, np.ndarray)
            if residue_index.ndim == 2:
                if residue_index.shape[0] != 1:
                    raise ValueError(
                        f"Cannot handle batched inputs, residue_index has shape {residue_index.shape}"
                    )
                residue_index = residue_index[0]
        assert isinstance(residue_index, np.ndarray)

        if residue_type is None:
            residue_type = np.zeros((seqlen))
        elif isinstance(residue_type, torch.Tensor):
            residue_type = residue_type.cpu().numpy()
            assert isinstance(residue_type, np.ndarray)
            if residue_type.ndim == 2:
                if residue_type.shape[0] != 1:
                    raise ValueError(
                        f"Cannot handle batched inputs, residue_type has shape {residue_type.shape}"
                    )
                residue_type = residue_type[0]
        assert isinstance(residue_type, np.ndarray)

        if insertion_code is None:
            insertion_code = np.array(["" for _ in range(seqlen)])

        if confidence is None:
            confidence = np.ones(seqlen, dtype=np.float32)
        elif isinstance(confidence, torch.Tensor):
            confidence = confidence.cpu().numpy()
            assert isinstance(confidence, np.ndarray)
            if confidence.ndim == 2:
                if confidence.shape[0] != 1:
                    raise ValueError(
                        f"Cannot handle batched inputs, confidence has shape {confidence.shape}"
                    )
                confidence = confidence[0]
        assert isinstance(confidence, np.ndarray)

        return cls(
            id=id,
            sequence=sequence,
            sequence_fragment=sequence_fragment,
            chain_id=chain_id,
            entity_id=entity_id,
            atom37_positions=atom37_positions,
            atom37_mask=atom_mask,
            residue_index=residue_index,
            residue_type=residue_type,
            insertion_code=insertion_code,
            confidence=confidence,
            cc=cc,
        )


    # @classmethod
    # def from_atom37(
    #     cls,
    #     atom37_positions: torch.Tensor,
    #     *,
    #     id: str | None = None,
    #     sequence: str | None = None,
    #     sequence_fragment: str | None = None,  ### 我加的
    #     chain_id: str | None = None,
    #     entity_id: int | None = None,
    #     residue_index: torch.Tensor | None = None,
    #     insertion_code: np.ndarray | None = None,
    #     confidence: torch.Tensor | None = None,
    # ):
    #     if isinstance(atom37_positions, torch.Tensor):
    #         atom37_positions = atom37_positions
    #         if atom37_positions.ndim == 4:
    #             if atom37_positions.shape[0] != 1:
    #                 raise ValueError(
    #                     f"Cannot handle batched inputs, atom37_positions has shape {atom37_positions.shape}"
    #                 )
    #             atom37_positions = atom37_positions[0]

    #     # assert isinstance(atom37_positions, np.ndarray)
    #     seqlen = atom37_positions.shape[0]

    #     atom_mask = torch.isfinite(atom37_positions).all(-1)

    #     if id is None:
    #         id = ""

    #     if sequence is None:
    #         sequence = "A" * seqlen

    #     # hz add
    #     if sequence_fragment is None:
    #         sequence_fragment = "A" * seqlen

    #     if chain_id is None:
    #         chain_id = "A"

    #     if residue_index is None:
    #         residue_index = torch.arange(1, seqlen + 1)
    #     # elif isinstance(residue_index, torch.Tensor):
    #     #     residue_index = residue_index
    #     #     residue_index = residue_index.cpu().numpy()
    #     #     assert isinstance(residue_index, np.ndarray)
    #     #     if residue_index.ndim == 2:
    #     #         if residue_index.shape[0] != 1:
    #     #             raise ValueError(
    #     #                 f"Cannot handle batched inputs, residue_index has shape {residue_index.shape}"
    #     #             )
    #     #         residue_index = residue_index[0]
    #     # assert isinstance(residue_index, np.ndarray)

    #     if insertion_code is None:
    #         insertion_code = np.array(["" for _ in range(seqlen)])

    #     if confidence is None:
    #         confidence = torch.ones(seqlen, dtype=torch.float32)
    #     # elif isinstance(confidence, torch.Tensor):
    #         # confidence = confidence.cpu().numpy()
    #     #     assert isinstance(confidence, np.ndarray)
    #     #     if confidence.ndim == 2:
    #     #         if confidence.shape[0] != 1:
    #     #             raise ValueError(
    #     #                 f"Cannot handle batched inputs, confidence has shape {confidence.shape}"
    #     #             )
    #     #         confidence = confidence[0]
    #     # assert isinstance(confidence, np.ndarray)

    #     return cls(
    #         id=id,
    #         sequence=sequence,
    #         sequence_fragment=sequence_fragment,
    #         chain_id=chain_id,
    #         entity_id=entity_id,
    #         atom37_positions=atom37_positions,
    #         atom37_mask=atom_mask,
    #         residue_index=residue_index,
    #         insertion_code=insertion_code,
    #         confidence=confidence,
    #     )
    
    @classmethod
    def from_atom14(
        cls,
        atom14_positions: np.ndarray | torch.Tensor,
        *,
        id: str | None = None,
        sequence: str | None = None,
        sequence_fragment: str | None = None,  ### 我加的
        chain_id: str | None = None,
        entity_id: int | None = None,
        residue_index: np.ndarray | torch.Tensor | None = None,
        residue_type: np.ndarray | torch.Tensor | None = None,
        insertion_code: np.ndarray | None = None,
        confidence: np.ndarray | torch.Tensor | None = None,
        cc: float = -1.0,
    ):
        if isinstance(atom14_positions, np.ndarray):
            atom14_positions = torch.from_numpy(atom14_positions)

        aatype = np.array([
                RC.restype_order.get(
                    res_symbol, RC.restype_num
                ) for res_symbol in sequence
        ])
        aatype = torch.from_numpy(aatype)
       

        return cls.from_atom14_aatype(
            atom14_positions,
            aatype,
            id=id,
            sequence=sequence,
            sequence_fragment=sequence_fragment,
            chain_id=chain_id,
            entity_id=entity_id,
            residue_index=residue_index,
            residue_type=residue_type,
            insertion_code=insertion_code,
            confidence=confidence,
            cc=cc,
        )


    @classmethod
    def from_atom14_aatype(
        cls,
        atom14_positions: np.ndarray | torch.Tensor,
        aatype: np.ndarray | torch.Tensor,
        id: str | None = None,
        sequence: str | None = None,
        sequence_fragment: str | None = None,  ### 我加的
        chain_id: str | None = None,
        entity_id: int | None = None,
        residue_index: np.ndarray | torch.Tensor | None = None,
        residue_type: np.ndarray | torch.Tensor | None = None,
        insertion_code: np.ndarray | None = None,
        confidence: np.ndarray | torch.Tensor | None = None,
        cc: float = -1.0,
    ):
        seqlen = atom14_positions.shape[0]
        
        if isinstance(atom14_positions, np.ndarray):
            atom14_positions = torch.from_numpy(atom14_positions)
        
        if isinstance(aatype, np.ndarray):
            aatype = torch.from_numpy(aatype)

        atom37_positions, atom_mask = atom14_to_atom37(atom14_positions, aatype)
        # breakpoint()
        if isinstance(atom14_positions, torch.Tensor):
            # atom14_positions = atom14_positions.cpu().numpy()
            # atom_mask = atom_mask.cpu().numpy()
            if atom14_positions.ndim == 4:
                if atom14_positions.shape[0] != 1:
                    raise ValueError(
                        f"Cannot handle batched inputs, atom37_positions has shape {atom14_positions.shape}"
                    )
                atom14_positions = atom14_positions[0]
                atom_mask = atom_mask[0]

        # assert isinstance(atom14_positions, np.ndarray)




        # atom37_positions = np.zeros_like([seqlen, 37, 3])

        # atom_mask = np.isfinite(atom37_positions).all(-1)


        if id is None:
            id = ""

        if sequence is None:
            sequence = ''.join([RC.restypes[aatype[i]] for i in range(seqlen)])
            # seq.append()
            # sequence = "A" * seqlen

        # hz add
        if sequence_fragment is None:
            sequence_fragment = sequence

        if chain_id is None:
            chain_id = "A"

        if residue_index is None:
            residue_index = np.arange(1, seqlen + 1)
        elif isinstance(residue_index, torch.Tensor):
            residue_index = residue_index.cpu().numpy()
            assert isinstance(residue_index, np.ndarray)
            if residue_index.ndim == 2:
                if residue_index.shape[0] != 1:
                    raise ValueError(
                        f"Cannot handle batched inputs, residue_index has shape {residue_index.shape}"
                    )
                residue_index = residue_index[0]
        assert isinstance(residue_index, np.ndarray)

        if residue_type is None:
            residue_type = np.zeros((seqlen))
        elif isinstance(residue_type, torch.Tensor):
            residue_type = residue_type.cpu().numpy()
            assert isinstance(residue_type, np.ndarray)
            if residue_type.ndim == 2:
                if residue_type.shape[0] != 1:
                    raise ValueError(
                        f"Cannot handle batched inputs, residue_type has shape {residue_type.shape}"
                    )
                residue_type = residue_type[0]
        assert isinstance(residue_type, np.ndarray)

        if insertion_code is None:
            insertion_code = np.array(["" for _ in range(seqlen)])

        if confidence is None:
            confidence = np.ones(seqlen, dtype=np.float32)
        elif isinstance(confidence, torch.Tensor):
            confidence = confidence.cpu().numpy()
            assert isinstance(confidence, np.ndarray)
            if confidence.ndim == 2:
                if confidence.shape[0] != 1:
                    raise ValueError(
                        f"Cannot handle batched inputs, confidence has shape {confidence.shape}"
                    )
                confidence = confidence[0]
        assert isinstance(confidence, np.ndarray)
        return cls(
            id=id,
            sequence=sequence,
            sequence_fragment=sequence_fragment,
            chain_id=chain_id,
            entity_id=entity_id,
            atom37_positions=atom37_positions,
            atom37_mask=atom_mask,
            residue_index=residue_index,
            residue_type=residue_type,
            insertion_code=insertion_code,
            confidence=confidence,
            cc=cc,
        )
        
    # @classmethod
    # def from_atom14_aatype(
    #     cls,
    #     atom14_positions: torch.Tensor,
    #     aatype: torch.Tensor,
    #     id: str | None = None,
    #     sequence: str | None = None,
    #     sequence_fragment: str | None = None,  ### 我加的
    #     chain_id: str | None = None,
    #     entity_id: int | None = None,
    #     residue_index: torch.Tensor | None = None,
    #     insertion_code: np.ndarray | None = None,
    #     confidence: torch.Tensor | None = None,
    # ):
    #     seqlen = atom14_positions.shape[0]
        
    #     if isinstance(atom14_positions, np.ndarray):
    #         atom14_positions = torch.from_numpy(atom14_positions)
        
    #     if isinstance(aatype, np.ndarray):
    #         aatype = torch.from_numpy(aatype)

    #     atom37_positions, atom_mask = atom14_to_atom37(atom14_positions, aatype)
    #     # breakpoint()
    #     # if isinstance(atom14_positions, torch.Tensor):
    #     #     atom14_positions = atom14_positions.cpu().numpy()
    #     #     atom_mask = atom_mask.cpu().numpy()
    #     #     if atom14_positions.ndim == 4:
    #     #         if atom14_positions.shape[0] != 1:
    #     #             raise ValueError(
    #     #                 f"Cannot handle batched inputs, atom37_positions has shape {atom14_positions.shape}"
    #     #             )
    #     #         atom14_positions = atom14_positions[0]
    #     #         atom_mask = atom_mask[0]

    #     # assert isinstance(atom14_positions, np.ndarray)




    #     # atom37_positions = np.zeros_like([seqlen, 37, 3])

    #     # atom_mask = np.isfinite(atom37_positions).all(-1)


    #     if id is None:
    #         id = ""

    #     if sequence is None:
    #         sequence = ''.join([RC.restypes[aatype[i]] for i in range(seqlen)])
    #         # seq.append()
    #         # sequence = "A" * seqlen

    #     # hz add
    #     if sequence_fragment is None:
    #         sequence_fragment = sequence

    #     if chain_id is None:
    #         chain_id = "A"

    #     if residue_index is None:
    #         residue_index = torch.arange(1, seqlen + 1)
    #     # elif isinstance(residue_index, torch.Tensor):
    #     #     residue_index = residue_index.cpu().numpy()
    #     #     assert isinstance(residue_index, np.ndarray)
    #     #     if residue_index.ndim == 2:
    #     #         if residue_index.shape[0] != 1:
    #     #             raise ValueError(
    #     #                 f"Cannot handle batched inputs, residue_index has shape {residue_index.shape}"
    #     #             )
    #     #         residue_index = residue_index[0]
    #     # assert isinstance(residue_index, np.ndarray)

    #     if insertion_code is None:
    #         insertion_code = np.array(["" for _ in range(seqlen)])

    #     if confidence is None:
    #         confidence = torch.ones(seqlen, dtype=torch.float32)
    #     # elif isinstance(confidence, torch.Tensor):
    #         # confidence = confidence.cpu().numpy()
    #     #     assert isinstance(confidence, np.ndarray)
    #     #     if confidence.ndim == 2:
    #     #         if confidence.shape[0] != 1:
    #     #             raise ValueError(
    #     #                 f"Cannot handle batched inputs, confidence has shape {confidence.shape}"
    #     #             )
    #     #         confidence = confidence[0]
    #     # assert isinstance(confidence, np.ndarray)
    #     # breakpoint()
    #     return cls(
    #         id=id,
    #         sequence=sequence,
    #         sequence_fragment=sequence_fragment,
    #         chain_id=chain_id,
    #         entity_id=entity_id,
    #         atom37_positions=atom37_positions,
    #         atom37_mask=atom_mask,
    #         residue_index=residue_index,
    #         insertion_code=insertion_code,
    #         confidence=confidence,
    #     )
       

    @classmethod
    def from_backbone_atom_coordinates(
        cls,
        backbone_atom_coordinates: np.ndarray | torch.Tensor,
        **kwargs,
    ):
        """Create a ProteinChain from a set of backbone atom coordinates.

        This function simply expands the seqlen x 3 x 3 array of backbone atom
        coordinates to a seqlen x 37 x 3 array of all atom coordinates, with the padded
        positions set to infinity. This allows us to use from_atom37 to create the
        appropriate ProteinChain object with the appropriate atom37_mask.

        This function passes all kwargs to from_atom37.
        """
        if isinstance(backbone_atom_coordinates, torch.Tensor):
            backbone_atom_coordinates = backbone_atom_coordinates.cpu().numpy()
            if backbone_atom_coordinates.ndim == 4:
                if backbone_atom_coordinates.shape[0] != 1:
                    raise ValueError(
                        f"Cannot handle batched inputs, backbone_atom_coordinates has "
                        f"shape {backbone_atom_coordinates.shape}"
                    )
                backbone_atom_coordinates = backbone_atom_coordinates[0]

        assert isinstance(backbone_atom_coordinates, np.ndarray)
        assert backbone_atom_coordinates.ndim == 3
        assert backbone_atom_coordinates.shape[-2] == 3
        assert backbone_atom_coordinates.shape[-1] == 3

        atom37_positions = np.full(
            (backbone_atom_coordinates.shape[0], 37, 3),
            np.inf,
            dtype=backbone_atom_coordinates.dtype,
        )
        atom37_positions[:, :3, :] = backbone_atom_coordinates

        return cls.from_atom37(
            atom37_positions=atom37_positions,
            **kwargs,
        )
    
    @classmethod
    def from_file(
        cls,
        path: PathOrBuffer,
    ) -> "ProteinChain":
        cls.path = path
        pathl = Path(path)
        cls.id = pathl.stem
        cls.suffix = pathl.suffix
        if cls.suffix == ".pdb":
            return cls.from_pdb_full(path)
        elif cls.suffix == ".cif":
            return cls.from_cif(path)


    @classmethod
    def from_pdb_full(
        cls,
        path: PathOrBuffer,
        chain_id: str = "detect",
        id: str | None = None,
        is_predicted: bool = False,
        replace_type: str | None = None,

    ) -> "ProteinChain":
        """Return a ProteinStructure object from an pdb file.

        Args:
            path (str | Path | io.TextIO): Path or buffer to read pdb file from. Should be uncompressed.
            id (str, optional): String identifier to assign to structure. Will attempt to infer otherwise.
            is_predicted (bool): If True, reads b factor as the confidence readout. Default: False.
            chain_id (str, optional): Select a chain corresponding to (author) chain id. "detect" uses the
                first detected chain
        """
        # if cfg.DEBUG:
        #     print(chain_id, '-------------0---------')
        if id is not None:
            file_id = id
        else:
            if isinstance(path, (Path, str)):
                file_id = Path(path).with_suffix("").name
            else:
                file_id = "null"

        atom_array, seq_dict = read_pdb_structure(
            path, model=1, extra_fields=["b_factor"]
        )

        
        # print(f"atom_array: {len(atom_array)} seq_dict: {len(seq_dict["seq_chain_id"])} ")

        if chain_id == "detect":
            chain_id = atom_array.chain_id[0]
        atom_array = atom_array[
            bs.filter_amino_acids(atom_array)
            & ~atom_array.hetero
            & (atom_array.chain_id == chain_id)
        ]
        if len(atom_array) == 0:
            return None
        # breakpoint()
        # if chain_id == "C":
        #     breakpoint()
        # seq_dict["seq_residue"] = seq_dict["seq_residue"][
        #     seq_dict["seq_chain_id"] == chain_id
        # ]
        # seq_dict["seq_res_id"] = seq_dict["seq_res_id"][
        #     seq_dict["seq_chain_id"] == chain_id
        # ]
        # seq_dict["seq_chain_id"] = seq_dict["seq_chain_id"][
        #     seq_dict["seq_chain_id"] == chain_id
        # ]

        if seq_dict:
            seq_dict["seq_residue"] = seq_dict["seq_residue"][
                seq_dict["seq_chain_id"] == chain_id
            ]
            seq_dict["seq_res_id"] = seq_dict["seq_res_id"][
                seq_dict["seq_chain_id"] == chain_id
            ]
            seq_dict["seq_chain_id"] = seq_dict["seq_chain_id"][
                seq_dict["seq_chain_id"] == chain_id
            ]
             
        entity_id = 1  # Not supplied in PDBfiles

        # hz modified
        dict_3to1 = PDBData.protein_letters_3to1_extended
        dict_3to1['UNK'] = 'A'
        #

        nonempty_monomers = [monomer for monomer in bs.residue_iter(atom_array) if len(monomer) > 0]
        if len(nonempty_monomers) == 0:
            return None

        sequence_fragment = "".join(
            (
                r
                if len(r := dict_3to1.get(monomer[0].res_name, "X"))
                == 1
                else "X"
            )
            for monomer in nonempty_monomers
        )
        # breakpoint()
        # print("sequence_fragment: ", sequence_fragment)
        if len(seq_dict["seq_residue"])>0:
            sequence = "".join(
                (
                    r
                    if len(r := dict_3to1.get(residue, "X"))
                    == 1
                    else "X"
                )
                for residue in seq_dict["seq_residue"]
            )
        else:
            # sequence = sequence_fragment

            seq_dict["seq_res_id"] = []
            min_res_id = None
            max_res_id = None
            residues = []
            for monomer in nonempty_monomers:
                res_id = monomer[0].res_id
                res_name3 = monomer[0].res_name
                res_name1 = dict_3to1.get(res_name3, "X")
                residues.append((res_id, res_name1, res_name3))
                if min_res_id is None or res_id < min_res_id:
                    min_res_id = res_id
                if max_res_id is None or res_id > max_res_id:
                    max_res_id = res_id
            sequence = ""
            seq_residue = []
            seq_res_id = []
            if min_res_id is not None and max_res_id is not None:
                # 补齐前面的缺失部分
                for res_id in range(1, min_res_id):
                    sequence += "X"
                    seq_residue.append("UNK")
                    seq_res_id.append(res_id)
                # 补齐中间和后面的缺失部分
                for res_id in range(min_res_id, max_res_id + 1):
                    found = False
                    for r_id, r_name1, r_name3 in residues:
                        if r_id == res_id:
                            sequence += r_name1
                            seq_residue.append(r_name3)
                            seq_res_id.append(res_id)
                            found = True
                            break
                    if not found:
                        sequence += "X"
                        seq_residue.append("UNK")
                        seq_res_id.append(res_id)

            seq_dict = {
                'sequence': sequence,
                'seq_residue': seq_residue,
                'seq_res_id': seq_res_id,
                'seq_chain_id': [chain_id] * len(sequence),
            }  
            # breakpoint()
        num_res = len(sequence)
        # if cfg.DEBUG:
        #     print(chain_id, '-------------1---------')
        atom_positions = np.full(
            [num_res, RC.atom_type_num, 3],
            np.nan,
            dtype=np.float32,
        )
        atom_mask = np.full(
            [num_res, RC.atom_type_num],
            False,
            dtype=bool,
        )
        residue_index = np.full([num_res], -1, dtype=np.int64)
        residue_type = np.full([num_res], -1, dtype=np.int64)
        insertion_code = np.full([num_res], "", dtype="<U4")

        confidence = np.ones(
            [num_res],
            dtype=np.float32,
        )
        s_f = ['_']*num_res
        if replace_type:
            s_f = [replace_type]*num_res

        ### 我改的：
        res_from_ATOM_list = []
        res_list = nonempty_monomers

        for res in res_list:
            res_from_ATOM_list.append(res[0].res_id)

        # if len(seq_dict["seq_res_id"]) != len(res_from_ATOM_list):
        #     print(f"seq_res_id ({len(seq_dict['seq_res_id'])}) and res_from_ATOM_list ({len(res_from_ATOM_list)}) do not match")
        sequence_fragment = list(sequence_fragment)
        # print("sequence_fragment: ", sequence_fragment)
        # if cfg.DEBUG:
        #     print(chain_id, '-------------2---------')

        record = 0 
        # if chain_id == "C":
        if len(seq_dict["seq_residue"])>0:
            for i, res in enumerate(seq_dict["seq_residue"]):
                chain = atom_array[atom_array.chain_id == chain_id]
                assert isinstance(chain, bs.AtomArray)
                # res2 = list(bs.residue_iter(atom_array))[i] # res from ATOM
                if seq_dict["seq_res_id"][i] in res_from_ATOM_list :
                    res2 = res_list[record] # res from ATOM
                    res_index = res2[0].res_id
                    residue_index[i] = res_index
                    # breakpoint()
                    residue_type[i] = res_types_dict.get(res2[0].res_name,20)
                    insertion_code[i] = res2[0].ins_code
                    s_f[i] = sequence_fragment[record]

                    # Atom level features
                    for atom in res2:
                        atom_name = atom.atom_name
                        if atom_name == "SE" and atom.res_name == "MSE":
                            # Put the coords of the selenium atom in the sulphur column
                            atom_name = "SD"

                        if atom_name in RC.atom_order:
                            atom_positions[i, RC.atom_order[atom_name]] = atom.coord
                            atom_mask[i, RC.atom_order[atom_name]] = True
                            if is_predicted and atom_name == "CA":
                                confidence[i] = atom.b_factor
                    record = record + 1

                    # print(res2[0].res_name == res) 
                else :
                    res_index = i + 1
                    residue_index[i] = res_index
                    residue_type[i] = 20

            sequence_fragment = "".join( n for n in s_f)
            
        # else:
        #     chain = atom_array[atom_array.chain_id == chain_id]
        #     for i in range(len(atom_positions)):
        #         res2 = res_list[record] # res from ATOM
        #         res_index = res2[0].res_id
        #         residue_index[i] = res_index
        #         insertion_code[i] = res2[0].ins_code
        #         s_f[i] = sequence_fragment[record]

        #         # Atom level features
        #         for atom in res2:
        #             atom_name = atom.atom_name
        #             if atom_name == "SE" and atom.res_name == "MSE":
        #                 # Put the coords of the selenium atom in the sulphur column
        #                 atom_name = "SD"

        #             if atom_name in RC.atom_order:
        #                 atom_positions[i, RC.atom_order[atom_name]] = atom.coord
        #                 atom_mask[i, RC.atom_order[atom_name]] = True
        #                 if is_predicted and atom_name == "CA":
        #                     confidence[i] = atom.b_factor
        #         record = record + 1
        #     sequence_fragment = "".join( n for n in s_f)




        # if cfg.DEBUG:
        #     print(chain_id, '-------------3---------')
        # assert all(sequence), "Some residue name was not specified correctly"
        # print("sequence_fragment: ", sequence_fragment)
        # print("s_f: ", s_f)
        # if chain_id == "C":
        #     breakpoint()
        # breakpoint()

        return cls(
            id=file_id,
            sequence_fragment=sequence_fragment, ##待修改
            sequence=sequence,
            chain_id=chain_id,
            entity_id=entity_id,
            atom37_positions=atom_positions,
            atom37_mask=atom_mask,
            residue_index=residue_index,
            residue_type=residue_type,
            insertion_code=insertion_code,
            confidence=confidence,
        )

    @classmethod
    def from_pdb(
        cls,
        path: PathOrBuffer,
        chain_id: str = "detect",
        id: str | None = None,
        is_predicted: bool = False,
        replace_type: str | None = None,
        format:str | None = None
    ) -> "ProteinChain":
        """Return a ProteinStructure object from an pdb file.

        Args:
            path (str | Path | io.TextIO): Path or buffer to read pdb file from. Should be uncompressed.
            id (str, optional): String identifier to assign to structure. Will attempt to infer otherwise.
            is_predicted (bool): If True, reads b factor as the confidence readout. Default: False.
            chain_id (str, optional): Select a chain corresponding to (author) chain id. "detect" uses the
                first detected chain
        """
        print("chain_id:", chain_id)
        assert format == 'full' or format == None ,"format can only be 'full' of None"
        if format == 'full':
            return cls.from_pdb_full(path, chain_id, id, is_predicted)

        if id is not None:
            file_id = id
        else:
            if isinstance(path, (Path, str)):
                file_id = Path(path).with_suffix("").name
            else:
                file_id = "null"

        atom_array, _ = read_pdb_structure(
            path, model=1, extra_fields=["b_factor"]
        )
        if chain_id == "detect":
            chain_id = atom_array.chain_id[0]
        atom_array = atom_array[
            bs.filter_amino_acids(atom_array)
            & ~atom_array.hetero
            & (atom_array.chain_id == chain_id)
        ]
        if len(atom_array)==0:
            return None

        entity_id = 1  # Not supplied in PDBfiles

        # hz modified
        dict_3to1 = PDBData.protein_letters_3to1_extended
        dict_3to1['UNK'] = 'G'
        # breakpoint()
        # print("atom_array: ", len(atom_array))
        sequence = "".join(
            (
                r
                # if len(r := PDBData.protein_letters_3to1.get(monomer[0].res_name, "X"))
                # 
                if len(r := dict_3to1.get(monomer[0].res_name, "X"))
                == 1
                else "X"
            )
            for monomer in bs.residue_iter(atom_array) 
        )
        num_res = len(sequence)
        # print(sequence, num_res)

        atom_positions = np.full(
            [num_res, RC.atom_type_num, 3],
            np.nan,
            dtype=np.float32,
        )
        atom_mask = np.full(
            [num_res, RC.atom_type_num],
            False,
            dtype=bool,
        )
        residue_index = np.full([num_res], -1, dtype=np.int64)
        insertion_code = np.full([num_res], "", dtype="<U4")

        confidence = np.ones(
            [num_res],
            dtype=np.float32,
        )

        for i, res in enumerate(bs.residue_iter(atom_array)):
            chain = atom_array[atom_array.chain_id == chain_id]
            assert isinstance(chain, bs.AtomArray)

            res_index = res[0].res_id
            residue_index[i] = res_index
            insertion_code[i] = res[0].ins_code

            # Atom level features
            for atom in res:
                atom_name = atom.atom_name
                if atom_name == "SE" and atom.res_name == "MSE":
                    # Put the coords of the selenium atom in the sulphur column
                    atom_name = "SD"

                if atom_name in RC.atom_order:
                    atom_positions[i, RC.atom_order[atom_name]] = atom.coord
                    atom_mask[i, RC.atom_order[atom_name]] = True
                    if is_predicted and atom_name == "CA":
                        confidence[i] = atom.b_factor

        assert all(sequence), "Some residue name was not specified correctly"

        return cls(
            id=file_id,
            sequence_fragment=sequence, ##待修改
            sequence=sequence,
            chain_id=chain_id,
            entity_id=entity_id,
            atom37_positions=atom_positions,
            atom37_mask=atom_mask,
            residue_index=residue_index,
            residue_type=np.zeros((num_res)),
            insertion_code=insertion_code,
            confidence=confidence,
        )

    @classmethod
    def from_cif(
        cls,
        path: PathOrBuffer,
        chain_id: str = "detect",
        id: str | None = None,
        is_predicted: bool = False,
        replace_type: str | None = None,
        accept_hetero: bool = True,
    ) -> "ProteinChain":
        """Return a ProteinStructure object from an cif file.

        Args:
            path (str | Path | io.TextIO): Path or buffer to read cif file from. Should be uncompressed.
            id (str, optional): String identifier to assign to structure. Will attempt to infer otherwise.
            is_predicted (bool): If True, reads b factor as the confidence readout. Default: False.
            chain_id (str, optional): Select a chain corresponding to (author) chain id. "detect" uses the
                first detected chain
        """

        atom_array, seq_dict = read_cif_structure(
            path,
            model=1,
            extra_fields=["b_factor"],
            use_author_fields=False,
        )
        return cls.from_cif_atom_array(atom_array, seq_dict, path, chain_id, id, is_predicted, replace_type, accept_hetero)


    @classmethod
    def from_cif_atom_array(
        cls,
        atom_array,
        seq_dict_,
        path,
        chain_id: str = "detect",
        id: str | None = None,
        is_predicted: bool = False,
        replace_type: str | None = None,
        accept_hetero: bool = True,
    ) -> "ProteinChain":
        """Return a ProteinStructure object from an cif file.

        Args:
            path (str | Path | io.TextIO): Path or buffer to read cif file from. Should be uncompressed.
            id (str, optional): String identifier to assign to structure. Will attempt to infer otherwise.
            is_predicted (bool): If True, reads b factor as the confidence readout. Default: False.
            chain_id (str, optional): Select a chain corresponding to (author) chain id. "detect" uses the
                first detected chain
        """
        # atom_array = deepcopy(atom_array_)
        seq_dict   = deepcopy(seq_dict_)
        if id is not None:
            file_id = id
        else:
            if isinstance(path, (Path, str)):
                file_id = Path(path).with_suffix("").name
            else:
                file_id = "null"
    
        if chain_id == "detect":
            chain_id = atom_array.chain_id[0]
        if accept_hetero:
            atom_array = atom_array[
                bs.filter_amino_acids(atom_array)
                & (atom_array.chain_id == chain_id)
            ]
        else:
            atom_array = atom_array[
                bs.filter_amino_acids(atom_array)
                & ~atom_array.hetero
                & (atom_array.chain_id == chain_id)
            ]
        # breakpoint()
        if len(atom_array) == 0:
            return None
        # print("atom_array:",len(atom_array))

        ### 我改的：

        if chain_id == "detect":
            chain_id = atom_array.chain_id[0]
        # seq_dict_2 = seq_dict.copy()
        if seq_dict:
            seq_dict["seq_residue"] = seq_dict["seq_residue"][
                seq_dict["seq_chain_id"] == chain_id
            ]
            seq_dict["seq_res_id"] = seq_dict["seq_res_id"][
                seq_dict["seq_chain_id"] == chain_id
            ]
            seq_dict["seq_chain_id"] = seq_dict["seq_chain_id"][
                seq_dict["seq_chain_id"] == chain_id
            ]
        # print("seq_dict:",len(seq_dict["seq_chain_id"]))

        entity_id = 1  # Not supplied in CIFfiles
        if len(seq_dict["seq_chain_id"]) == 0:
            breakpoint()
        # sequence = "".join(
        #     (
        #         r
        #         if len(r := PDBData.protein_letters_3to1.get(monomer[0].res_name, "X"))
        #         == 1
        #         else "X"
        #     )
        #     for monomer in bs.residue_iter(atom_array)
        # )
        # num_res = len(sequence)
        ### 我改的：
        # print(seq_dict['seq_residue'])
        # print(seq_dict)
        # sequence_fragment = "".join(
        #     (
        #         r
        #         if len(r := PDBData.protein_letters_3to1.get(monomer[0].res_name, "X"))
        #         == 1
        #         else "X"
        #     )
        #     for monomer in bs.residue_iter(atom_array)
        # )
        dict_3to1 = PDBData.protein_letters_3to1_extended
        dict_3to1['UNK'] = 'G'
        sequence_fragment = "".join(
            (
                r
                if len(r := dict_3to1.get(monomer[0].res_name, "X"))
                == 1
                else "X"
            )
            for monomer in bs.residue_iter(atom_array)
        )
        num_res = len(sequence_fragment)
        if seq_dict:
            # sequence = "".join(
            #     (
            #         r
            #         if len(r := PDBData.protein_letters_3to1.get(residue, "X"))
            #         == 1
            #         else "X"
            #     )
            #     for residue in seq_dict["seq_residue"]
            # )
            sequence = "".join(
                (
                    r
                    if len(r := dict_3to1.get(residue, "X"))
                    == 1
                    else "X"
                )
                for residue in seq_dict["seq_residue"]
            )
            num_res = len(sequence)
        # print("sequence-F：",sequence_fragment)
        # print("sequence 长度：",num_res)
        # breakpoint()
        # read_cif_structure already keeps atom_array and seq_dict in the same
        # numbering scheme. Rebasing atom IDs here corrupts author-numbered CIFs.
        shift_res_num = 0
        atom_positions = np.full(
            [num_res, RC.atom_type_num, 3],
            np.nan,
            dtype=np.float32,
        )
        # seq_mask = np.full(
        #     [num_res, RC.atom_type_num, 3],
        #     False,
        #     dtype=bool,
        # )
        atom_mask = np.full(
            [num_res, RC.atom_type_num],
            False,
            dtype=bool,
        )

        residue_index = np.full([num_res], -1, dtype=np.int64)
        residue_type = np.full([num_res], -1, dtype=np.int64)
        insertion_code = np.full([num_res], "", dtype="<U4")

        confidence = np.ones(
            [num_res],
            dtype=np.float32,
        )
        s_f = ['_']*num_res
        if replace_type:
            s_f = [replace_type]*num_res

        if not seq_dict:
            for i, res in enumerate(bs.residue_iter(atom_array)):
                chain = atom_array[atom_array.chain_id == chain_id]
                j = i + shift_res_num

                assert isinstance(chain, bs.AtomArray)

                res_index = res[0].res_id + shift_res_num
                residue_index[j] = res_index 
                insertion_code[j] = res[0].ins_code
                # Atom level features
                for atom in res:
                    atom_name = atom.atom_name
                    if atom_name == "SE" and atom.res_name == "MSE":
                        # Put the coords of the selenium atom in the sulphur column
                        atom_name = "SD"

                    if atom_name in RC.atom_order:
                        atom_positions[j, RC.atom_order[atom_name]] = atom.coord
                        atom_mask[j, RC.atom_order[atom_name]] = True
                        if is_predicted and atom_name == "CA":
                            confidence[j] = atom.b_factor
        
        ### 我改的：
        if seq_dict:
            res_list = list(bs.residue_iter(atom_array))
            res_from_ATOM_list = [res[0].res_id for i, res in enumerate(res_list)]
            # for i, res in enumerate(res_list):
            #     res_from_ATOM_list.append(res[0].res_id+ shift_res_num)
            
            # print("res_from_ATOM_list:",res_from_ATOM_list)
            # print("FALLID:",seq_dict["seq_res_id"])
            # if len(seq_dict["seq_res_id"]) != len(res_from_ATOM_list):
            #     print(f"seq_res_id ({len(seq_dict['seq_res_id'])}) and res_from_ATOM_list ({len(res_from_ATOM_list)}) do not match")
            sequence_fragment = list(sequence_fragment)
            record = 0 # 计数器
            # print("seq_residue: ", len(seq_dict["seq_residue"]))
            for i, res in enumerate(seq_dict["seq_residue"]):
                j = i + shift_res_num
                # if chain_id=='E':
                #     breakpoint()

                chain = atom_array[atom_array.chain_id == chain_id]
                assert isinstance(chain, bs.AtomArray) , f"{type(chain)} is not match {bs.AtomArray}"
                # res2 = list(bs.residue_iter(atom_array))[i] # res from ATOM
                if seq_dict["seq_res_id"][i] in res_from_ATOM_list :
                    
                    # if record > len(res_list) -1:
                    #     print(f"res_list ({len(res_list)}) and res_from_ATOM_list ({record}) do not match")

                        # breakpoint()
                    res2 = res_list[record] # res from ATOM
                    res_index = res2[0].res_id

                    residue_index[i] = res_index
                    residue_type[i] = res_types_dict.get(res2[0].res_name, 20)
                    insertion_code[i] = res2[0].ins_code
                    s_f[i] = sequence_fragment[record]

                    # Atom level features
                    for atom in res2:
                        atom_name = atom.atom_name
                        if atom_name == "SE" and atom.res_name == "MSE":
                            # Put the coords of the selenium atom in the sulphur column
                            atom_name = "SD"

                        if atom_name in RC.atom_order:
                            atom_positions[i, RC.atom_order[atom_name]] = atom.coord
                            atom_mask[i, RC.atom_order[atom_name]] = True
                            if is_predicted and atom_name == "CA":
                                confidence[i] = atom.b_factor
                    record = record + 1

                    # print(res2[0].res_name == res) 
                else :
                    res_index = (
                        int(seq_dict["seq_res_id"][i])
                        if i < len(seq_dict["seq_res_id"])
                        else i + 1
                    )
                    residue_index[i] = res_index
                    residue_type[i] = 20


                


                
            
        #     print("",res," ")
        # first_res = list(bs.residue_iter(atom_array))[0]
        # print("bs的第一个残基：",first_res)  ##我加的
        # print(first_res[0])
        # print(first_res[0].res_id)  # 58
        # print(first_res[0].ins_code)  # 空
        # print(first_res[0].chain_id)  # C
        # print(first_res[0].res_name)  # GLN


        # for i, res in enumerate(bs.residue_iter(atom_array)):
        #     chain = atom_array[atom_array.chain_id == chain_id]
        #     assert isinstance(chain, bs.AtomArray)

        #     res_index = res[0].res_id
        #     residue_index[i] = res_index
        #     insertion_code[i] = res[0].ins_code

        #     # Atom level features
        #     for atom in res:
        #         atom_name = atom.atom_name
        #         if atom_name == "SE" and atom.res_name == "MSE":
        #             # Put the coords of the selenium atom in the sulphur column
        #             atom_name = "SD"

        #         if atom_name in RC.atom_order:
        #             atom_positions[i, RC.atom_order[atom_name]] = atom.coord
        #             atom_mask[i, RC.atom_order[atom_name]] = True
        #             if is_predicted and atom_name == "CA":
        #                 confidence[i] = atom.b_factor
        if seq_dict:
            assert all(sequence), "Some residue name was not specified correctly"

            sequence_fragment = "".join( n for n in s_f)
        else:
            sequence = sequence_fragment

        # print(chain_id, len(atom_positions))
        if len(atom_positions)==0:
            breakpoint()
        # if chain_id=='E':
        # breakpoint()
        # print(sequence)
        # print(sequence_fragment)
        
        return cls(
            id=file_id,
            sequence_fragment=sequence_fragment,
            sequence=sequence,
            chain_id=chain_id,
            entity_id=entity_id,
            atom37_positions=atom_positions,
            atom37_mask=atom_mask,
            residue_index=residue_index,
            residue_type=residue_type,
            insertion_code=insertion_code,
            confidence=confidence,
            # seq_mask=seq_mask
        )


    @classmethod
    def from_rcsb(
        cls,
        pdb_id: str,
        chain_id: str = "detect", 
        format : str = "pdb"
    ):
        assert format == "pdb" or format == "cif" , "format can only be pdb or cif"
        f: io.StringIO = rcsb.fetch(pdb_id, format)  # type: ignore
        if format == "pdb":
            return cls.from_pdb(f, chain_id=chain_id, id=pdb_id)
        else :
            return cls.from_cif(f, chain_id=chain_id, id=pdb_id)
    
       
    @classmethod
    def from_atomarray(
        cls,
        atom_array: bs.AtomArray,
        id: str | None = None,
        format : str = "pdb"
    ) -> "ProteinChain":
        assert format == "pdb" or format == "cif" , "format can only be pdb or cif"
        if format == "pdb":
            """A simple converter from bs.AtomArray -> ProteinChain.
            Uses PDB file format as intermediate."""
            # pdb_file = bs.io.pdb.PDBFile()  # pyright: ignore
            # pdb_file.set_structure(atom_array)
            # buf = io.StringIO()
            # pdb_file.write(buf)
            # buf.seek(0)
            # return cls.from_pdb(buf, id=id)
            atom_array = atom_array.copy()
            atom_array.box = None  # remove surrounding box, from_pdb won't handle this
            pdb_file = PDBFile()  # pyright: ignore
            pdb_file.set_structure(atom_array)

            buf = io.StringIO()
            pdb_file.write(buf)
            buf.seek(0)
            return cls.from_pdb(buf, id=id)
        else :
            """A simple converter from bs.AtomArray -> ProteinChain.
            Uses CIF file format as intermediate."""
            # cif_file = bs.io.pdbx.CIFFile()  # pyright: ignore
            CIFFile, _, _ = _import_pdbx()
            cif_file = CIFFile()  # pyright: ignore
            cif_file.set_structure(atom_array)
            buf = io.StringIO()
            cif_file.write(buf)
            buf.seek(0)
            return cls.from_cif(buf, id=id)

    def get_normalization_frame(self) -> Affine3D:
        """Given a set of coordinates, compute a single frame.
        Specifically, we compute the average position of the N, CA, and C atoms use those 3 points to construct a frame using the Gram-Schmidt algorithm. The average CA position is used as the origin of the frame.

        Returns:
            Affine3D: [] tensor of Affine3D frame
        """
        coords = torch.from_numpy(self.atom37_positions)
        frame = get_protein_normalization_frame(coords)

        return frame

    def apply_frame(self, frame: Affine3D) -> ProteinChain:
        """Given a frame, apply the frame to the protein's coordinates.

        Args:
            frame (Affine3D): [] tensor of Affine3D frame

        Returns:
            ProteinChain: Transformed protein chain
        """
        coords = torch.from_numpy(self.atom37_positions).to(frame.trans.dtype)
        coords = apply_frame_to_coords(coords, frame)
        atom37_positions = coords.numpy()
        return replace(self, atom37_positions=atom37_positions)
    
    def apply_frame2(self, frame: Affine3D) -> ProteinChain:
        """Given a frame, apply the frame to the protein's coordinates.

        Args:
            frame (Affine3D): [] tensor of Affine3D frame

        Returns:
            ProteinChain: Transformed protein chain
        """
        coords = torch.from_numpy(self.atom37_positions).to(frame.trans.dtype)
        coords = apply_frame_to_coords2(coords, frame)
        atom37_positions = coords.numpy()
        return replace(self, atom37_positions=atom37_positions)

    def apply_tran_degree(self, t, angle) -> ProteinChain:
        if not isinstance(t, torch.Tensor):
            t = torch.from_numpy(t)
        if not isinstance(angle, torch.Tensor):
            angle = torch.from_numpy(angle)
        # breakpoint()
        frame = Affine3D.from_tensor_pair(t.float(), angle.float(), degree=True)
        return self.apply_frame2(frame)

    def apply_tran_rot(self, t, rot, degree=False) -> ProteinChain:
        """
        Apply translation and rotation to the protein chain.
        
        Args:
            t: Translation vector (3,) or (batch, 3)
            rot: Rotation matrix (3, 3) or (batch, 3, 3) or Euler angles (3,) or (batch, 3)
            degree: If True, rot contains Euler angles in degrees. If False, rot is a rotation matrix.
        
        Returns:
            ProteinChain: Transformed protein chain
        """
        if not isinstance(t, torch.Tensor):
            t = torch.from_numpy(t)
        if not isinstance(rot, torch.Tensor):
            rot = torch.from_numpy(rot)
            
        # Use the same logic as structure.transform(rot_mtx, real_trans)
        # If degree=False, assume rot is already a rotation matrix
        # If degree=True, convert Euler angles to rotation matrix
        frame = Affine3D.from_tensor_pair(t.float(), rot.float(), degree=degree)
        return self.apply_frame2(frame)
        
    def normalize_coordinates(self) -> ProteinChain:
        """Normalize the coordinates of the protein chain."""
        return self.apply_frame(self.get_normalization_frame())

    def infer_oxygen(self) -> ProteinChain:
        """Oxygen position is fixed given N, CA, C atoms. Infer it if not provided."""
        O_vector = torch.tensor([0.6240, -1.0613, 0.0103], dtype=torch.float32)
        N, CA, C = torch.from_numpy(self.atoms[["N", "CA", "C"]]).float().unbind(dim=1)
        N = torch.roll(N, -3)
        N[..., -1, :] = torch.nan

        # Get the frame defined by the CA-C-N atom
        frames = Affine3D.from_graham_schmidt(CA, C, N)
        O = frames.apply(O_vector)
        atom37_positions = self.atom37_positions.copy()
        atom37_mask = self.atom37_mask.copy()

        atom37_positions[:, RC.atom_order["O"]] = O.numpy()
        atom37_mask[:, RC.atom_order["O"]] = ~np.isnan(
            atom37_positions[:, RC.atom_order["O"]]
        ).any(-1)
        new_chain = replace(
            self, atom37_positions=atom37_positions, atom37_mask=atom37_mask
        )
        return new_chain

    @cached_property
    def inferred_cbeta(self) -> np.ndarray:
        """Infer cbeta positions based on N, C, CA."""
        N, CA, C = np.moveaxis(self.atoms[["N", "CA", "C"]], 1, 0)
        # See usage in trDesign codebase.
        # https://github.com/gjoni/trDesign/blob/f2d5930b472e77bfacc2f437b3966e7a708a8d37/02-GD/utils.py#L140
        CB = infer_CB(C, N, CA, 1.522, 1.927, -2.143)
        return CB

    def infer_cbeta(self, infer_cbeta_for_glycine: bool = False) -> ProteinChain:
        """Return a new chain with inferred CB atoms at all residues except GLY.

        Args:
            infer_cbeta_for_glycine (bool): If True, infers a beta carbon for glycine
                residues, even though that residue doesn't have one.  Default off.

                NOTE: The reason for having this switch in the first place
                is that sometimes we want a (inferred) CB coordinate for every residue,
                for example for making a pairwise distance matrix, or doing an RMSD
                calculation between two designs for a given structural template, w/
                CB atoms.
        """
        atom37_positions = self.atom37_positions.copy()
        atom37_mask = self.atom37_mask.copy()

        inferred_cbeta_positions = self.inferred_cbeta
        if not infer_cbeta_for_glycine:
            inferred_cbeta_positions[np.array(list(self.sequence)) == "G", :] = np.NAN

        atom37_positions[:, RC.atom_order["CB"]] = inferred_cbeta_positions
        atom37_mask[:, RC.atom_order["CB"]] = ~np.isnan(
            atom37_positions[:, RC.atom_order["CB"]]
        ).any(-1)
        new_chain = replace(
            self, atom37_positions=atom37_positions, atom37_mask=atom37_mask
        )
        return new_chain

    @cached_property
    def pdist_CA(self) -> np.ndarray:
        CA = self.atoms["CA"]
        pdist_CA = squareform(pdist(CA))
        return pdist_CA

    @cached_property
    def pdist_CB(self) -> np.ndarray:
        pdist_CB = squareform(pdist(self.inferred_cbeta))
        return pdist_CB

    @classmethod
    def as_complex(cls, chains: Sequence[ProteinChain]):
        raise RuntimeError(
            ".as_complex() has been deprecated in favor of .concat(). "
            ".concat() will eventually be deprecated in favor of ProteinComplex..."
        )

    @classmethod
    def concat(cls, chains: Sequence[ProteinChain]):
        def join_arrays(arrays: Sequence[np.ndarray], sep: np.ndarray):
            full_array = []
            for array in arrays:
                full_array.append(array)
                full_array.append(sep)
            full_array = full_array[:-1]
            return np.concatenate(full_array, 0)

        sep_tokens = {
            "residue_index": np.array([-1]),
            "residue_type": np.array([-1]),
            "insertion_code": np.array([""]),
            "atom37_positions": np.full([1, 37, 3], np.nan),
            "atom37_mask": np.zeros([1, 37]),
            "confidence": np.array([0]),
        }

        array_args: dict[str, np.ndarray] = {
            name: join_arrays([getattr(chain, name) for chain in chains], sep)
            for name, sep in sep_tokens.items()
        }

        return cls(
            id=chains[0].id,
            sequence=CHAIN_BREAK_STR.join(chain.sequence for chain in chains),
            sequence_fragment=CHAIN_BREAK_STR.join(chain.sequence_fragment for chain in chains),
            chain_id="A",
            entity_id=None,
            **array_args,
            cc=float(np.mean([chain.cc for chain in chains], 0)),
        )

    def select_residue_indices(
        self, indices: list[int | str], ignore_x_mismatch: bool = False
    ) -> ProteinChain:
        numeric_indices = [
            idx if isinstance(idx, int) else int(idx[1:]) for idx in indices
        ]
        mask = np.isin(self.residue_index, numeric_indices)
        new = self[mask]
        mismatches = []
        for aa, idx in zip(new.sequence, indices):
            if isinstance(idx, int):
                continue
            if aa == "X" and ignore_x_mismatch:
                continue
            if aa != idx[0]:
                mismatches.append((aa, idx))
        if mismatches:
            mismatch_str = "; ".join(
                f"Position {idx[1:]}, Expected: {idx[0]}, Received: {aa}"
                for aa, idx in mismatches
            )
            raise RuntimeError(mismatch_str)

        return new

    @classmethod
    def my_concat(cls, chains: Sequence[ProteinChain]):
        def join_arrays(arrays: Sequence[np.ndarray], sep: np.ndarray):
            full_array = []
            for array in arrays:
                full_array.append(array)
                full_array.append(sep)
            full_array = full_array[:-1]
            return np.concatenate(full_array, 0)

        sep_tokens = {
            "residue_index": np.array([-1]),
            "residue_type": np.array([-1]),
            "insertion_code": np.array([""]),
            "atom37_positions": np.full([1, 37, 3], np.nan),
            "atom37_mask": np.zeros([1, 37]),
            "confidence": np.array([0]),
        }

        array_args: dict[str, np.ndarray] = {
            name: join_arrays([getattr(chain, name) for chain in chains], sep)
            for name, sep in sep_tokens.items()
        }

        return cls(
            id=chains[0].id,
            sequence=CHAIN_BREAK_STR.join(chain.sequence for chain in chains),
            sequence_fragment=CHAIN_BREAK_STR.join(chain.sequence_fragment for chain in chains),
            # chain_id="A",
            chain_id=CHAIN_BREAK_STR.join(chain.chain_id for chain in chains),
            entity_id=None,
            **array_args,
            cc=float(np.mean([chain.cc for chain in chains], 0)),
        )
    
