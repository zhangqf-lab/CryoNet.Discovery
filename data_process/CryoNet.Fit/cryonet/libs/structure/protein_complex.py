from __future__ import annotations

import io
import itertools
import re
import warnings
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
from pathlib import Path
from subprocess import check_output
from tempfile import TemporaryDirectory, NamedTemporaryFile
from typing import Any, Iterable, Sequence
from copy import deepcopy
import numpy as np
import biotite.structure as bs

from concurrent.futures import ProcessPoolExecutor, as_completed

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from biotite.database import rcsb
from biotite.structure.io.pdb import PDBFile

import torch

from cryonet.np import residue_constants_th as residue_constants
from cryonet.libs.structure.affine3d import Affine3D
from cryonet.libs.structure.aligner import Aligner
from cryonet.libs.structure.boxes3d import Boxes
from cryonet.libs.structure.misc import slice_python_object_as_numpy
from cryonet.libs.structure.protein_chain import (
    PathOrBuffer,
    ProteinChain,
    atom_types_set,
    res_types_set,
    restype_name_to_atom14_names,
    _set_pdb_structure,
)
from cryonet.libs.structure.biotite_compat import read_cif_structure, read_pdb_structure


from cryonet.libs.structure.protein_structure import (
    index_by_atom_name,
)
from cryonet.libs.structure.hy36 import encode_chain_id

from cryonet.libs.density.density import DensityInfo, mol_atom_density
from cryonet import config as cfg

# SINGLE_LETTER_CHAIN_IDS = (
#     "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
# )

CHAIN_BREAK_STR = "|"


def _require_blob_dependencies():
    try:
        import brotli
        import msgpack
        import msgpack_numpy
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "ProteinComplex blob serialization requires optional dependencies "
            "`brotli`, `msgpack` and `msgpack-numpy`."
        ) from exc
    msgpack_numpy.patch()
    return brotli, msgpack


def complex_list_to_complex(pclist: list[ProteinComplex], chain_ids: list[str] = None) -> ProteinComplex:
    complex_chains = []
    for pc in pclist:
        for chain in pc.chain_iter():
            complex_chains.append(chain)

    if chain_ids is None:
        chain_ids = [encode_chain_id(i).strip() for i in range(len(complex_chains))]
    else:
        assert len(chain_ids) == len(complex_chains)
    return protein_chain_list_to_protein_complex(complex_chains, chain_ids)


def protein_chain_to_protein_complex(chain: ProteinChain) -> ProteinComplex:
    if "|" not in chain.sequence:
        return ProteinComplex.from_chains([chain])
    chain_breaks = np.array(list(chain.sequence)) == "|"
    chain_break_inds = np.where(chain_breaks)[0]
    chain_break_inds = np.concatenate([[0], chain_break_inds, [len(chain)]])
    chain_break_inds = np.array(list(zip(chain_break_inds[:-1], chain_break_inds[1:])))
    complex_chains = []
    for start, end in chain_break_inds:
        if start != 0:
            start += 1
        complex_chains.append(chain[start:end])
    complex_chains = [
        ProteinChain.from_atom37(
            chain.atom37_positions,
            sequence=chain.sequence,
            sequence_fragment=chain.sequence_fragment,
            chain_id=encode_chain_id(i).strip(),
            entity_id=i,
            cc=chain.cc,
        )
        for i, chain in enumerate(complex_chains)
    ]
    return ProteinComplex.from_chains(complex_chains)


def __parse_pc__(
    path: PathOrBuffer, 
    use_author_fields: bool = False, 
    use_atom_site: bool = False, 
    ):
    try:
        atom_array, seq_dict = read_cif_structure(
            path,
            model=1,
            extra_fields=["b_factor"],
            use_author_fields=use_author_fields,
            use_atom_site=use_atom_site,
        )
    except:
        print(f"error in reading cif file: {path}")
        return None

    # if seq_dict is None or 'seq_chain_id' not in seq_dict:
    #     atom_array, seq_dict = get_structure(
    #         CIFFile.read(path),
    #         model=1,
    #         extra_fields=["b_factor"],
    #         use_author_fields=use_author_fields,
    #         use_atom_site=True,
    #     )
    if seq_dict is None or 'seq_chain_id' not in seq_dict:
        print(f"error in reading cif sequence metadata: {path}")
        return None

    chain_ids = np.unique(seq_dict['seq_chain_id']).tolist()
    # print("chain_ids: ", len(chain_ids), chain_ids)
    # breakpoint()
    chains = []
    for chainID in chain_ids:
        chain = ProteinChain.from_cif_atom_array(atom_array.copy() , seq_dict.copy(), path, chainID, replace_type='X')
        if chain is not None:
            chains.append(chain)
    if len(chains)==0:
        return None
    # breakpoint()

    return ProteinComplex.from_chains(chains)


def _hamming_distance(a: str, b: str) -> int:
    """Compute Hamming-like distance allowing different lengths.
    - Remove chain break markers '|' and whitespace before comparing
    - Count mismatches up to min length
    - Add absolute length difference as penalty
    """
    if a is None or b is None:
        return 10**9
    aa = str(a).replace('|', '').replace('\n', '').replace('\r', '').strip().upper()
    bb = str(b).replace('|', '').replace('\n', '').replace('\r', '').strip().upper()
    la, lb = len(aa), len(bb)
    lm = min(la, lb)
    mismatches = sum(1 for i in range(lm) if aa[i] != bb[i])
    return mismatches + abs(la - lb)


def choose_pc(path, use_author_fields=False, use_atom_site=False):
    """Choose between two ProteinComplex objects.
    1) If one is None, return the other. If both are None, return None.
    2) If both exist, compute Hamming distance between sequence and sequence_fragment
       for each, and return the one with the smaller distance.
    """

    attempts = [(use_author_fields, use_atom_site)]
    for attempt in (
        (True, False),
        (False, False),
        (True, True),
        (False, True),
    ):
        if attempt not in attempts:
            attempts.append(attempt)

    candidates = []
    for attempt_idx, (author_fields, atom_site) in enumerate(attempts):
        pc = __parse_pc__(
            path,
            use_author_fields=author_fields,
            use_atom_site=atom_site,
        )
        if pc is not None:
            candidates.append((attempt_idx, pc))

    if not candidates:
        return None

    return min(
        candidates,
        key=lambda item: (
            _hamming_distance(item[1].sequence, item[1].sequence_fragment),
            item[0],
        ),
    )[1]

    # pc_at = __parse_pc__(path, use_author_fields=True, use_atom_site=False)
    # return pc_at


    # if pc_af is None and pc_at is None:
    #     return None
    # if pc_af is None:
    #     return pc_at
    # if pc_at is None:
    #     return pc_af

    # d_af = _hamming_distance(pc_af.sequence, pc_af.sequence_fragment)
    # d_at = _hamming_distance(pc_at.sequence, pc_at.sequence_fragment)
    
    # if cfg.DEBUG :
    #     if d_af > d_at:
    #         print(f'f: {d_af}, t: {d_at} reading {path} using use_author_fields=True')
    #     else:
    #         print(f"f: {d_af}, t: {d_at}")
            
    # # return pc_af if d_af <= d_at else pc_at
    # # 16715
    # return pc_af if d_af > d_at else pc_at


def protein_chain_list_to_protein_complex(chains: list[ProteinChain], chain_ids: list[str] = None) -> ProteinComplex:
    # if "|" not in chain.sequence:
    #     return ProteinComplex.from_chains([chain])
    # chain_breaks = np.array(list(chain.sequence)) == "|"
    # chain_break_inds = np.where(chain_breaks)[0]
    # chain_break_inds = np.concatenate([[0], chain_break_inds, [len(chain)]])
    # chain_break_inds = np.array(list(zip(chain_break_inds[:-1], chain_break_inds[1:])))
    # complex_chains = []
    # for start, end in chain_break_inds:
    #     if start != 0:
    #         start += 1
    #     complex_chains.append(chain[start:end])
    # breakpoint()
    if chain_ids is None:
        chain_ids = [encode_chain_id(i).strip() for i in range(len(chains))]
    else:
        assert len(chain_ids) == len(chains)
    complex_chains = []
    for i, chain in enumerate(chains):
        chain = ProteinChain.from_atom37(
            chain.atom37_positions,
            sequence=chain.sequence,
            sequence_fragment=chain.sequence_fragment,
            chain_id=chain_ids[i],
            entity_id=i,
            cc=chain.cc,
        )
        # breakpoint()
        complex_chains.append(chain)
        
    return ProteinComplex.from_chains(complex_chains)



def protein_chain_file_list_to_protein_complex(chain_paths: list[str]) -> ProteinComplex:
    complex_chains = [
        ProteinChain.from_pdb_full(path)
        for path in chain_paths
    ]
    # return ProteinComplex.from_chains(complex_chains)
    return protein_chain_list_to_protein_complex(complex_chains)


@dataclass
class ProteinComplexMetadata:
    entity_lookup: dict[int, int]
    chain_lookup: dict[int, str]
    chainprev_lookup: dict[int, str]
    chain_boundaries: list[tuple[int, int]]
    group_lookup: dict[int, list]
    chaincc_lookup: dict[int, float] = field(default_factory=dict)
    # groupseq_lookup: dict[int, str]
    

@dataclass
class DockQSingleScore:
    native_chains: tuple[str, str]
    DockQ: float
    interface_rms: float
    ligand_rms: float
    fnat: float
    fnonnat: float
    clashes: float
    F1: float
    DockQ_F1: float


@dataclass
class DockQResult:
    total_dockq: float
    native_interfaces: int
    chain_mapping: dict[str, str]
    interfaces: dict[tuple[str, str], DockQSingleScore]
    # zip(aligned.chain_iter(), native.chain_iter()) gives you the pairing
    # aligned.rmsd(native) should give you a low rmsd irrespective of shuffling
    aligned: ProteinComplex
    aligned_rmsd: float


class AtomIndexer:
    def __init__(self, structure: ProteinComplex, property: str, dim: int):
        self.structure = structure
        self.property = property
        self.dim = dim

    def __getitem__(self, atom_names: str | list[str]) -> np.ndarray:
        return index_by_atom_name(
            getattr(self.structure, self.property), atom_names, self.dim
        )

def get_chain_ids(cif_file):              
    mmcif_dict = MMCIF2Dict(cif_file)
    label_asym_ids = mmcif_dict['_atom_site.label_asym_id']
    label_comp_ids = mmcif_dict['_atom_site.label_comp_id']
    label_seq_ids = mmcif_dict['_atom_site.label_seq_id']
    
    amino_acids = {
        'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
        'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'
    }
    
    amino_acid_chains = set()
    chain_residue_count = {}
    for asym_id, comp_id, seq_id in zip(label_asym_ids, label_comp_ids, label_seq_ids):
        # if asym_id== "A":
        #     breakpoint()
        if comp_id in amino_acids:
            amino_acid_chains.add(asym_id)
            if asym_id not in chain_residue_count:
                chain_residue_count[asym_id] = set()
            chain_residue_count[asym_id].add(seq_id)
    
    unique_chain_ids = np.unique(np.array(label_asym_ids))
    # print("unique_chain_ids:", len(unique_chain_ids), unique_chain_ids)
    chain_ids_including_amino_acids = [
        chain_id for chain_id in unique_chain_ids 
        if chain_id in amino_acid_chains and len(chain_residue_count.get(chain_id, [])) > 1
    ]
    # print("chain_ids_including_amino_acids:", len(chain_ids_including_amino_acids), chain_ids_including_amino_acids)

    return chain_ids_including_amino_acids


def build_group_info(seq2names):
    """
    Build the configure dictionary from seq2names

    Parameters
    ------------------
    seq2names: dict
        A mapping from name -> sequence
    seq_info_dict: dict
        A mapping from name -> seq_type
        seq_type can be 'Multimer' (d is a integer), 'Monomer'
    
    Return
    ------------------
    config_dict: dict
        A dictionary to record the group information
    """
    # config_dict = {
    #     "seq_file": "",      # modified to backbone
    #     "map_file": "",
    #     "group2templ_info": {},   # to be improved
    #     "group2templ": {},   # to be improved
    #     "seq2names": seq2names,   # to be improved
    # }
    
    seq_idx = 1
    for group_idx, (seq, names) in enumerate(seq2names.items()):

        # print("group_idx:", group_idx)
        # print("seq in seq_info_dict:", seq in seq_info_dict)
        # print("seq_info_dict[seq]:", seq_info_dict[seq])

        rep_num  = len(names)
        seq_type = 'Monomer'
        do_func  = 'split_templ_sword'
        
        group_info[group_idx] = {
            'seq':     seq,
            'seq_num': len(seq),
            'rep_num': rep_num,
        }

    return build_group_info

@dataclass
class ProteinComplex:
    """Dataclass with atom37 representation of an entire protein complex."""

    id: str
    sequence: str
    sequence_fragment: str
    entity_id: np.ndarray  # entities map to unique sequences
    chain_id: np.ndarray  # multiple chains might share an entity id
    sym_id: np.ndarray  # complexes might be copies of the same chain
    residue_index: np.ndarray
    residue_type: np.ndarray
    insertion_code: np.ndarray
    atom37_positions: np.ndarray
    atom37_mask: np.ndarray
    confidence: np.ndarray
    metadata: ProteinComplexMetadata
    cc: float = 0.0

    def __post_init__(self):
        l = len(self.sequence)
        assert self.atom37_positions.shape[0] == l, (self.atom37_positions.shape, l)
        assert self.atom37_mask.shape[0] == l, (self.atom37_mask.shape, l)
        assert self.residue_index.shape[0] == l, (self.residue_index.shape, l)
        assert self.residue_type.shape[0] == l, (self.residue_type.shape, l)
        assert self.insertion_code.shape[0] == l, (self.insertion_code.shape, l)
        assert self.confidence.shape[0] == l, (self.confidence.shape, l)
        assert self.entity_id.shape[0] == l, (self.entity_id.shape, l)
        assert self.chain_id.shape[0] == l, (self.chain_id.shape, l)
        assert self.sym_id.shape[0] == l, (self.sym_id.shape, l)

        # self.chain_list = []
        # self.chain_id_list = []
        # self.sequence_list = []
        # for chain in self.chain_iter():
        #     self.chain_list.append(chain)
        #     self.chain_id_list.append(chain.chain_id[0][0])
        #     self.sequence_list.append(chain.sequence)

        # = self.as_chains()
        # self.get_group()
        # self.chain_list = self.as_chains()
    
    def __repr__(self):
        """Print ProteinComplex object as .metadata"""
        # s = self.size
        info = f"{self.metadata}"
        return info

    def __getitem__(self, idx: int | list[int] | slice | np.ndarray):
        """This function slices protein complexes without consideration of chain breaks
        NOTE: When slicing with a boolean mask, it's possible that the output array won't
        be the expected length. This is because we do our best to preserve chainbreak tokens.
        """

        if isinstance(idx, int):
            idx = [idx]
        if isinstance(idx, list):
            raise ValueError(
                "ProteinComplex doesn't supports indexing with lists of indices"
            )

        if isinstance(idx, np.ndarray):
            is_chainbreak = np.asarray([s == "|" for s in self.sequence])
            idx = idx.astype(bool) | is_chainbreak

        complex = self._unsafe_slice(idx)
        if len(complex) == 0:
            return complex

        # detect runs of chainbreaks by searching for instances of '||' in complex.sequence
        chainbreak_runs = np.asarray(
            [
                complex.sequence[i : i + 2] == "||"
                for i in range(len(complex.sequence) - 1)
            ]
            + [complex.sequence[-1] == "|"]
        )
        # We should remove as many chainbreaks as possible from the start of the sequence
        for i in range(len(chainbreak_runs)):
            if complex.sequence[i] == "|":
                chainbreak_runs[i] = True
            else:
                break
        complex = complex._unsafe_slice(~chainbreak_runs)
        return complex

    def _unsafe_slice(self, idx: int | list[int] | slice | np.ndarray):
        sequence = slice_python_object_as_numpy(self.sequence, idx)
        sequence_fragment = slice_python_object_as_numpy(self.sequence_fragment, idx)
        sliced_chain_id = self.chain_id[..., idx]
        sliced_cc = self.cc
        try:
            chain_ids = np.asarray(sliced_chain_id).reshape(-1)
            chain_ids = chain_ids[chain_ids >= 0]
            if chain_ids.size > 0:
                sliced_cc = self.metadata.chaincc_lookup.get(int(chain_ids[0]), self.cc)
        except Exception:
            sliced_cc = self.cc
        return replace(
            self,
            sequence=sequence,
            sequence_fragment=sequence_fragment,
            entity_id=self.entity_id[..., idx],
            chain_id=sliced_chain_id,
            sym_id=self.sym_id[..., idx],
            residue_index=self.residue_index[..., idx],
            residue_type=self.residue_type[..., idx],
            insertion_code=self.insertion_code[..., idx],
            atom37_positions=self.atom37_positions[..., idx, :, :],
            atom37_mask=self.atom37_mask[..., idx, :],
            confidence=self.confidence[..., idx],
            cc=sliced_cc,
        )

    def __len__(self):
        return len(self.sequence)

    # def get_group(self):
    #     self.sequence_list = []

    @cached_property
    def atoms(self) -> AtomIndexer:
        return AtomIndexer(self, property="atom37_positions", dim=-2)

    def chain_iter(self) -> Iterable[ProteinChain]:
        boundaries = [i for i, s in enumerate(self.sequence) if s == "|"]
        boundaries = [-1, *boundaries, len(self)]
        for i in range(len(boundaries) - 1):
            c = self.__getitem__(slice(boundaries[i] + 1, boundaries[i + 1]))
            if len(c) > 0:
                yield c.as_chain()
            # else:
            #     breakpoint()

    def as_chain(self, force_conversion: bool = False) -> ProteinChain:
        """Convert the ProteinComplex to a ProteinChain.

        Args:
            force_conversion (bool): Forces the conversion into a protein chain even if the complex has multiple chains.
                The purpose of this is to use ProteinChain specific functions (like cbeta_contacts).

        """
        if not force_conversion:
            assert len(np.unique(self.chain_id)) == 1, f"{self.id}"
            assert len(np.unique(self.entity_id)) == 1, f"{self.id}"
            if self.chain_id[0] not in self.metadata.chain_lookup:
                warnings.warn("Chain ID not found in metadata, using 'A' as default")
            if self.entity_id[0] not in self.metadata.entity_lookup:
                warnings.warn("Entity ID not found in metadata, using None as default")
            chain_id = self.metadata.chain_lookup.get(self.chain_id[0], "A")
            chain_id_prev = self.metadata.chainprev_lookup.get(self.chain_id[0], "A")
            entity_id = self.metadata.entity_lookup.get(self.entity_id[0], None)
        else:
            chain_id = "A"
            chain_id_prev = "A"
            entity_id = None

        return ProteinChain(
            id=self.id,
            sequence=self.sequence,
            sequence_fragment=self.sequence_fragment,
            chain_id=chain_id,
            chain_id_prev=chain_id_prev,
            entity_id=entity_id,
            atom37_positions=self.atom37_positions,
            atom37_mask=self.atom37_mask,
            residue_index=self.residue_index,
            residue_type=self.residue_type,
            insertion_code=self.insertion_code,
            confidence=self.confidence,
            cc=self.cc,
        )



    @classmethod
    def from_file(
        cls,
        path: PathOrBuffer,
        use_author_fields: bool = False
    ) -> "ProteinComplex":
        cls.path = path
        pathl = Path(path)
        cls.id = pathl.stem
        cls.suffix = pathl.suffix
        if cls.suffix == ".pdb":
            return cls.from_pdb(path)
        elif cls.suffix == ".cif":
            return cls.from_cif(path, use_author_fields)

    

    @classmethod
    def from_pdb(cls, path: PathOrBuffer, id: str | None = None) -> "ProteinComplex":
        atom_array, seq_dict = read_pdb_structure(path, model=1, extra_fields=["b_factor"])
        chains = []

        # biotite.structure.chain_iter() may split a single author chain into
        # multiple segments when TER records are present. We need unique author
        # chain IDs here, otherwise full chains get duplicated downstream.
        chain_ids = []
        if seq_dict and len(seq_dict.get("seq_chain_id", [])) > 0:
            chain_ids = [str(cid) for cid in np.unique(seq_dict["seq_chain_id"]) if str(cid).strip()]
        if not chain_ids:
            chain_ids = [str(cid) for cid in np.unique(atom_array.chain_id) if str(cid).strip()]

        for chain_id in chain_ids:
            pchain = ProteinChain.from_pdb_full(path, chain_id=chain_id)
            if pchain is not None:
                chains.append(pchain)

        return ProteinComplex.from_chains(chains)


    @classmethod
    def from_cif(cls, path: PathOrBuffer, use_author_fields: bool = False) -> "ProteinComplex":
        pc = choose_pc(path, use_author_fields=use_author_fields)
        return pc

    @classmethod
    def from_rcsb(
        cls,
        pdb_id: str,
    ):
        """Fetch a protein complex from the RCSB PDB database."""
        f: io.StringIO = rcsb.fetch(pdb_id, "pdb")  # type: ignore
        return cls.from_pdb(f, id=pdb_id)

    def get_ca_coords(self):
        return self.atom37_positions[..., 1, :]

    def to_fasta(self, path: PathOrBuffer, fragment: bool = False):
        with open(path, 'w') as f1:
            seq_g = ""
            for chain in self.chain_iter():
                chainID = chain.chain_id
                if fragment:
                    if chain.sequence_fragment.strip() != "":
                        # sequence_fragment = f">{self.id}_{chainID}\n{chain.sequence_fragment}\n"
                        sequence_fragment = f">{chainID}\n{chain.sequence_fragment}\n"
                        seq_g += sequence_fragment
                else:
                    if chain.sequence.strip() != "":
                        # sequence = f">{self.id}_{chainID}\n{chain.sequence}\n"
                        sequence = f">{chainID}\n{chain.sequence}\n"
                        seq_g += sequence
                # chain.to_pdb(f"{tep_dir}/{filename}_{chainID}.pdb")
            f1.write(seq_g)

    def to_density(self, full_atom=True, resolution=3.0, voxel_size=1.0, device='cpu', datatype="numpy"):
        atom_array = None
        include_insertions = True
        # chain_ids_list = []

        for chain in self.chain_iter():
            carr = (
                chain.atom_array
                if include_insertions
                else chain.atom_array_no_insertions
            )
            if carr is None:
                continue
            if atom_array is None:
                atom_array = carr  
            else:
                # if atom_array is None or carr is None:
                    # breakpoint()
                atom_array = atom_array + carr
            # chain_ids_list.append(chain.chain_id)
        atom_weight_dict = {
            'C':12.0,
            'N':14.0,
            'O':16.0,
            'S':32.0,
        }
        coords = []
        weight = []
        # if atom_array == None:
        #     breakpoint()
        for atom in atom_array:
            coords.append(atom.coord)
            weight.append(atom_weight_dict.get(atom.element,14.0))
        coords = torch.from_numpy(np.array(coords))

        # breakpoint()
        if isinstance(voxel_size, np.ndarray) or isinstance(voxel_size, torch.Tensor) or isinstance(voxel_size, tuple) or isinstance(voxel_size, list):
            voxel_size = voxel_size[0]
        
        coords = coords.to(device) 
        density, offset = mol_atom_density(coords, weight, resolution, voxel_size, datatype=datatype)
        den = DensityInfo(density=density, offset=offset, apix=voxel_size, datatype=datatype, device=device)
        return den

    def set_cc(self, cc):
        self.cc = cc
        if len(self.metadata.chaincc_lookup) == 1:
            self.metadata.chaincc_lookup[0] = cc

    def get_cc(self, den_exp):
        pcompl_den_mol = self.to_density(full_atom=True, resolution=den_exp.resolution, voxel_size=den_exp.voxel_size, device='cpu', datatype="torch")
        cc = DensityInfo.get_cc(den_exp, pcompl_den_mol)
        self.set_cc(cc.item())
        del pcompl_den_mol
        return cc.item()


    def to_pdb(self, path: PathOrBuffer, include_insertions: bool = True):
        atom_array = None
        chain_ids_list = []
        for chain in self.chain_iter():
            carr = (
                chain.atom_array
                if include_insertions
                else chain.atom_array_no_insertions
            )
            atom_array = carr if atom_array is None else atom_array + carr
            chain_ids_list.append(chain.chain_id)

        chain_ids = "|".join(chain_ids_list)
        # breakpoint()
        f = PDBFile()
        # f.set_structure(atom_array)
        # breakpoint()
        # f.set_structure(atom_array, sequence=self.sequence)
        # if atom_array is None:
        #     breakpoint
        _set_pdb_structure(f, atom_array, sequence=self.sequence, ids=chain_ids)

        f.write(path)

    def to_cif(self, path: str):
        """
        Save the protein complex to a CIF file.
        
        Args:
            path: Path or buffer to write the CIF file to
            include_insertions: Whether to include insertion residues
        """
        from cryonet.data.template.parse.pdb import pdb_as_cif
        with NamedTemporaryFile(suffix=".pdb") as tmp_pdb_file:
            tmp_pdb_path = tmp_pdb_file.name
            self.to_pdb(tmp_pdb_path)
            pdb_as_cif(tmp_pdb_path, path)

    def to_pdb_string(self, include_insertions: bool = True) -> str:
        buf = io.StringIO()
        self.to_pdb(buf, include_insertions=include_insertions)
        buf.seek(0)
        return buf.read()

    
    def to_boxes(self):
        observed = np.asarray(self.atom37_mask).any(axis=1)
        if not observed.any():
            return None

        ca = self.get_ca_coords()[observed]
        if isinstance(ca, np.ndarray):
            ca = torch.from_numpy(ca)
        bb = torch.cat([ca, ca], dim=1)
        boxes = Boxes(bb)

        residue_type = np.asarray(self.residue_type)[observed]
        residue_index = np.asarray(self.residue_index)[observed]
        poses = np.asarray(self.atom37_positions)[observed]
        chain_ids = np.asarray(self.chain_id)[observed]
        scores = np.asarray(self.confidence)[observed]

        boxes.set_classes(residue_type)
        boxes.set_poses(poses)
        boxes.set_scores(scores)
        boxes.set_path(residue_index)
        boxes.set_res_nums(residue_index)
        boxes.set_chain_ids(chain_ids)
        return boxes

    def normalize_chain_ids_for_pdb(self):
        # Since PDB files have 1-letter chain IDs and don't support the idea of a symmetric index,
        # we can normalize it instead which might be necessary for DockQ and to_pdb.
        # ids = SINGLE_LETTER_CHAIN_IDS
        chains = []
        for i, chain in enumerate(self.chain_iter()):
            chain.chain_id = encode_chain_id(i).strip()
            if i > len(ids):
                raise RuntimeError("Too many chains to write to PDB file")
            chains.append(chain)

        return ProteinComplex.from_chains(chains)

    def state_dict(self, backbone_only=False):
        """This state dict is optimized for storage, so it turns things to fp16 whenever
        possible. Note that we also only support int32 residue indices, I'm hoping we don't
        need more than 2**32 residues..."""
        dct = {k: v for k, v in vars(self).items()}
        for k, v in dct.items():
            if isinstance(v, np.ndarray):
                if v.dtype == np.int64:
                    dct[k] = v.astype(np.int32)
                elif v.dtype in (np.float64, np.float32):
                    dct[k] = v.astype(np.float16)
            elif isinstance(v, ProteinComplexMetadata):
                dct[k] = asdict(v)
        dct["atom37_positions"] = dct["atom37_positions"][dct["atom37_mask"]]
        return dct

    def to_blob(self, backbone_only=False) -> bytes:
        brotli, msgpack = _require_blob_dependencies()
        return brotli.compress(msgpack.dumps(self.state_dict(backbone_only)), quality=5)

    @classmethod
    def from_state_dict(cls, dct):
        atom37 = np.full((*dct["atom37_mask"].shape, 3), np.nan)
        atom37[dct["atom37_mask"]] = dct["atom37_positions"]
        dct["atom37_positions"] = atom37
        dct = {
            k: (v.astype(np.float32) if k in ["atom37_positions", "confidence"] else v)
            for k, v in dct.items()
        }
        dct["metadata"] = ProteinComplexMetadata(**dct["metadata"])
        return cls(**dct)

    @classmethod
    def from_blob(cls, input: Path | str | io.BytesIO | bytes):
        """NOTE(@zlin): blob + sparse coding + brotli + fp16 reduces memory
        of chains from 52G/1M chains to 20G/1M chains, I think this is a good first
        shot at compressing and dumping chains to disk. I'm sure there's better ways."""
        if isinstance(input, (Path, str)):
            bytes = Path(input).read_bytes()
        elif isinstance(input, io.BytesIO):
            bytes = input.getvalue()
        else:
            bytes = input
        brotli, msgpack = _require_blob_dependencies()
        return cls.from_state_dict(
            msgpack.loads(brotli.decompress(bytes), strict_map_key=False)
        )

    @classmethod
    def from_chains(
        cls,
        chains: Sequence[ProteinChain]
    ):
        if not chains:
            raise ValueError(
                "Cannot create a ProteinComplex from an empty list of chains"
            )

        # TODO: Make a proper protein complex class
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
            "atom37_mask": np.zeros([1, 37], dtype=bool),
            "confidence": np.array([0]),
        }

        array_args: dict[str, np.ndarray] = {
            name: join_arrays([getattr(chain, name) for chain in chains], sep)
            for name, sep in sep_tokens.items()
        }

        check_if_rename_chain_id = False
        # 
        chain_id_list = []
        for i, c in enumerate(chains):
            if c.chain_id in chain_id_list:
                check_if_rename_chain_id = True
            else:
                chain_id_list.append(c.chain_id)
        
        if check_if_rename_chain_id:
            for i, c in enumerate(chains):
                chain_id_new = encode_chain_id(i).strip()
                # c.chain_id_prev = c.chain_id
                c.chain_id = chain_id_new

        multimer_arrays = []
        chain2num_max = -1
        chain2num = {}
        chainprev2num_max = -1
        num2chainprev = {}
        ent2num_max = -1
        ent2num = {}
        total_index = 0
        chain_boundaries = []
        chain2seq = {}
        chain2cc = {}
        for i, c in enumerate(chains):
            num_res = c.residue_index.shape[0]
            # print("c.chain_id: ",num_res, c.chain_id, chain2num)
            num2chainprev[i] = c.chain_id_prev
            chain2cc[i] = c.cc
            if c.chain_id not in chain2num:
                chain2num[c.chain_id] = (chain2num_max := chain2num_max + 1)
            chain_id_array = np.full([num_res], chain2num[c.chain_id], dtype=np.int64)
            chain2seq[c.chain_id] = c.sequence

            if c.entity_id is None:
                entity_num = (ent2num_max := ent2num_max + 1)
            else:
                if c.entity_id not in ent2num:
                    ent2num[c.entity_id] = (ent2num_max := ent2num_max + 1)
                entity_num = ent2num[c.entity_id]
            entity_id_array = np.full([num_res], entity_num, dtype=np.int64)

            sym_id_array = np.full([num_res], i, dtype=np.int64)

            multimer_arrays.append(
                {
                    "chain_id": chain_id_array,
                    "entity_id": entity_id_array,
                    "sym_id": sym_id_array,
                }
            )

            chain_boundaries.append((total_index, total_index + num_res))
            total_index += num_res + 1

        sep = np.array([-1])
        update = {
            name: join_arrays([dct[name] for dct in multimer_arrays], sep=sep)
            for name in ["chain_id", "entity_id", "sym_id"]
        }
        array_args.update(update)
        seq2chains = {}
        for cname, seq in chain2seq.items():
            seq2chains[seq] = seq2chains.get(seq, []) + [ cname ]

        num2chainname = {}
        for i, seq in enumerate(seq2chains):
            num2chainname[i] = seq2chains[seq]

        num2seq = {}
        for i, seq in enumerate(seq2chains):
            num2seq[i] = seq
        # print(num2seq)

        metadata = ProteinComplexMetadata(
            chain_boundaries=chain_boundaries,
            chain_lookup={v: k for k, v in chain2num.items()},
            chainprev_lookup={k: v for k, v in num2chainprev.items()},
            entity_lookup={v: k for k, v in ent2num.items()},
            group_lookup=num2chainname,
            chaincc_lookup=chain2cc,
            # groupseq_lookup=num2seq
        )
        # breakpoint()
        # seq2names = {}
        # for name, seq in name2seq.items():
        #     seq2names[seq] = seq2names.get(seq, []) + [ name ]
        # input_dict = build_config_dict(seq2names, seq_info_dict)


        cc_avg = sum(chain.cc for chain in chains) / len(chains)

        return cls(
            id=chains[0].id,
            sequence=CHAIN_BREAK_STR.join(chain.sequence for chain in chains),
            sequence_fragment=CHAIN_BREAK_STR.join(chain.sequence_fragment for chain in chains),
            metadata=metadata,
            **array_args,
            cc=cc_avg,
        )

    def get_group_chain_ids(self, chain_id):
        # print("chain_id: ", chain_id)

        group_lookup = self.metadata.group_lookup
        # print("group_lookup: ", group_lookup)
        if group_lookup is not None:
            for k,v in group_lookup.items():
                # print("k,v: ",k,v)
                if chain_id in v:
                    return v
        else:
            print("self.metadata: ", self.metadata)
            breakpoint()
        


    # @classmethod
    # def from_chains(
    #     cls,
    #     chains: Sequence[ProteinChain],
    # ):
    #     if not chains:
    #         raise ValueError(
    #             "Cannot create a ProteinComplex from an empty list of chains"
    #         )

    #     # TODO: Make a proper protein complex class
    #     def join_arrays(arrays: Sequence[torch.Tensor], sep: torch.Tensor):
    #         full_array = []
    #         for array in arrays:
    #             full_array.append(array)
    #             full_array.append(sep)
    #         full_array = full_array[:-1]
    #         # breakpoint()
    #         if isinstance(full_array[0], torch.Tensor):
    #             return torch.cat(full_array, 0)
    #         else:
    #             return np.concatenate(full_array, 0)

    #     sep_tokens = {
    #         "residue_index": torch.tensor([-1]),
    #         "insertion_code": np.array([""]),
    #         "atom37_positions": torch.full([1, 37, 3], torch.nan),
    #         "atom37_mask": torch.zeros([1, 37], dtype=bool),
    #         "confidence": torch.tensor([0]),
    #     }

    #     array_args: dict[str, torch.Tensor] = {
    #         name: join_arrays([getattr(chain, name) for chain in chains], sep)
    #         for name, sep in sep_tokens.items()
    #     }

    #     multimer_arrays = []
    #     chain2num_max = -1
    #     chain2num = {}
    #     ent2num_max = -1
    #     ent2num = {}
    #     total_index = 0
    #     chain_boundaries = []
    #     for i, c in enumerate(chains):
    #         num_res = c.residue_index.shape[0]
    #         if c.chain_id not in chain2num:
    #             chain2num[c.chain_id] = (chain2num_max := chain2num_max + 1)
    #         chain_id_array = torch.full([num_res], chain2num[c.chain_id], dtype=torch.int64)

    #         if c.entity_id is None:
    #             entity_num = (ent2num_max := ent2num_max + 1)
    #         else:
    #             if c.entity_id not in ent2num:
    #                 ent2num[c.entity_id] = (ent2num_max := ent2num_max + 1)
    #             entity_num = ent2num[c.entity_id]
    #         entity_id_array = torch.full([num_res], entity_num, dtype=torch.int64)

    #         sym_id_array = torch.full([num_res], i, dtype=torch.int64)

    #         multimer_arrays.append(
    #             {
    #                 "chain_id": chain_id_array,
    #                 "entity_id": entity_id_array,
    #                 "sym_id": sym_id_array,
    #             }
    #         )

    #         chain_boundaries.append((total_index, total_index + num_res))
    #         total_index += num_res + 1

    #     sep = torch.tensor([-1])
    #     update = {
    #         name: join_arrays([dct[name] for dct in multimer_arrays], sep=sep)
    #         for name in ["chain_id", "entity_id", "sym_id"]
    #     }
    #     array_args.update(update)

    #     metadata = ProteinComplexMetadata(
    #         chain_boundaries=chain_boundaries,
    #         chain_lookup={v: k for k, v in chain2num.items()},
    #         entity_lookup={v: k for k, v in ent2num.items()},
    #     )

    #     return cls(
    #         id=chains[0].id,
    #         sequence=CHAIN_BREAK_STR.join(chain.sequence for chain in chains),
    #         sequence_fragment=CHAIN_BREAK_STR.join(chain.sequence_fragment for chain in chains),
    #         metadata=metadata,
    #         **array_args,
    #     )

    def select_chains(self, chain_ids, use_prev=False, non_overlap_list=None, overlap_value=0.2, verbose=False) -> ProteinComplex:
        c_list = []
        for i,chain in  enumerate( self.chain_iter()):
            if use_prev:
                if self.metadata.chainprev_lookup[i] in chain_ids:
                    c_list.append(chain)
            else:
                if chain.chain_id in chain_ids:
                    c_list.append(chain)
        if len(c_list)==0:
            return None

        if non_overlap_list:
            from cryonet.libs.structure.chain_comparison import is_overlap

            non_overlap_complex = complex_list_to_complex(non_overlap_list)
            filtered = []
            for chain in c_list:
                is_ov, _, _ = is_overlap(
                    chain,
                    [non_overlap_complex],
                    found_value=overlap_value,
                    disable_mp=True,
                    return_values=True,
                )
                if is_ov:
                    if verbose:
                        print(f"chain {chain.chain_id} is overlapped, skipping")
                    continue
                filtered.append(chain)
            c_list = filtered

        if len(c_list) == 0:
            return None
        return ProteinComplex.from_chains(c_list)

    def select_chains_by_group(self, tem_gidies, grp_left, non_overlap_list, overlap_value=0.2, verbose=False,
                              return_selected_indices=False, use_prev=False) -> ProteinComplex:
        chaincc_lookup = self.metadata.chaincc_lookup
        chain_id_map = {i: chain for i, chain in enumerate(self.chain_iter())}
        group_candidates = {}

        for i, gidx in enumerate(tem_gidies):
            if gidx in grp_left and grp_left[gidx] > 0:
                cc_val = chaincc_lookup.get(i, 0.0) if chaincc_lookup else 0.0
                if not np.isfinite(cc_val) or cc_val <= 0:
                    if verbose:
                        print(f"  Skip chain {i} for group {gidx} due to invalid cc={cc_val}")
                    continue
                group_candidates.setdefault(gidx, []).append((i, cc_val))

        for gidx in group_candidates:
            group_candidates[gidx].sort(key=lambda x: x[1], reverse=True)

        c_list = []
        g_list = []
        grp_sel = {}
        non_overlap_complex = (
            complex_list_to_complex(non_overlap_list) if non_overlap_list else None
        )

        for tgt_gidx in grp_left.keys():
            if tgt_gidx not in group_candidates:
                continue

            grp_sel[tgt_gidx] = 0
            needed = grp_left[tgt_gidx]

            for chain_idx, cc_val in group_candidates[tgt_gidx]:
                if grp_sel[tgt_gidx] >= needed:
                    break
                chain = chain_id_map[chain_idx]
                if non_overlap_complex is not None:
                    from cryonet.libs.structure.chain_comparison import is_overlap

                    is_ov, _, _ = is_overlap(
                        chain,
                        [non_overlap_complex],
                        found_value=overlap_value,
                        disable_mp=True,
                        return_values=True,
                    )
                else:
                    is_ov = False

                if is_ov:
                    if verbose:
                        print(f"chain {chain.chain_id} (idx={chain_idx}) is overlapped, skipping")
                    continue

                grp_sel[tgt_gidx] += 1
                c_list.append(chain)
                g_list.append(tgt_gidx)
                if verbose:
                    print(f"  Selected chain {chain_idx} for group {tgt_gidx} (CC={cc_val:.3f})")

        if len(c_list) == 0:
            if return_selected_indices:
                return None, []
            return None
        if return_selected_indices:
            return ProteinComplex.from_chains(c_list), g_list
        return ProteinComplex.from_chains(c_list)
    
    def select_chain(self, chain_id, use_prev=False) -> ProteinChain:
        c_list = []
        for i,chain in  enumerate( self.chain_iter()):
            if use_prev:
                if self.metadata.chainprev_lookup[i] == chain_id:
                    return chain
            else:
                if chain.chain_id == chain_id:
                    return chain
        # if len(c_list)==0:
        #     if cfg.DEBUG:breakpoint()
        return None
            

    def apply_tran_degree(self, t, angle) -> ProteinComplex:
        chain_list = []
        for i, chain in enumerate(self.chain_iter()):
            chain = chain.apply_tran_degree(t, angle)
            chain_list.append(chain)
            # self.metadata.chainprev_lookup[i] = chain.chain_id
        return ProteinComplex.from_chains(chain_list)

        
    def apply_tran_rot(self, t, rot) -> ProteinComplex:
        chain_list = []
        for i, chain in enumerate(self.chain_iter()):
            chain = chain.apply_tran_rot(t, rot)
            chain_list.append(chain)
            # self.metadata.chainprev_lookup[i] = chain.chain_id
        return ProteinComplex.from_chains(chain_list)

    def infer_oxygen(self) -> ProteinComplex:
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

        atom37_positions[:, residue_constants.atom_order["O"]] = O.numpy()
        atom37_mask[:, residue_constants.atom_order["O"]] = ~np.isnan(
            atom37_positions[:, residue_constants.atom_order["O"]]
        ).any(-1)
        new_chain = replace(
            self, atom37_positions=atom37_positions, atom37_mask=atom37_mask
        )
        return new_chain

    @classmethod
    def concat(cls, objs: list[ProteinComplex]) -> ProteinComplex:
        pdb_ids = [obj.id for obj in objs]
        if len(set(pdb_ids)) > 1:
            raise RuntimeError(
                "Concatention of protein complexes across different PDB ids is unsupported"
            )
        return ProteinComplex.from_chains(
            list(itertools.chain.from_iterable(obj.chain_iter() for obj in objs))
        )

    def _sanity_check_complexes_are_comparable(self, other: ProteinComplex):
        assert len(self) == len(other), "Protein complexes must have the same length"
        assert len(list(self.chain_iter())) == len(
            list(other.chain_iter())
        ), "Protein complexes must have the same number of chains"

    def lddt_ca(
        self,
        target: ProteinComplex,
        mobile_inds: list[int] | np.ndarray | None = None,
        target_inds: list[int] | np.ndarray | None = None,
        compute_chain_assignment: bool = True,
        **kwargs,
    ) -> float | np.ndarray:
        """Compute the LDDT between this protein complex and another.

        Arguments:
            target (ProteinComplex): The other protein complex to compare to.
            mobile_inds (list[int], np.ndarray, optional): The indices of the mobile atoms to align. These are NOT residue indices
            target_inds (list[int], np.ndarray, optional): The indices of the target atoms to align. These are NOT residue indices

        Returns:
            float | np.ndarray: The LDDT score between the two protein chains, either
                a single float or per-residue LDDT scores if `per_residue` is True.
        """
        if compute_chain_assignment:
            aligned = self.dockq(target).aligned
        else:
            aligned = self
        from cryonet.libs.structure.metrics import compute_lddt_ca

        lddt = compute_lddt_ca(
            torch.tensor(aligned.atom37_positions[mobile_inds]).unsqueeze(0),
            torch.tensor(target.atom37_positions[target_inds]).unsqueeze(0),
            torch.tensor(aligned.atom37_mask[mobile_inds]).unsqueeze(0),
            **kwargs,
        )
        return float(lddt) if lddt.numel() == 1 else lddt.numpy().flatten()

    def gdt_ts(
        self,
        target: ProteinComplex,
        mobile_inds: list[int] | np.ndarray | None = None,
        target_inds: list[int] | np.ndarray | None = None,
        compute_chain_assignment: bool = True,
        **kwargs,
    ) -> float | np.ndarray:
        """Compute the GDT_TS between this protein complex and another.

        Arguments:
            target (ProteinComplex): The other protein complex to compare to.
            mobile_inds (list[int], np.ndarray, optional): The indices of the mobile atoms to align. These are NOT residue indices
            target_inds (list[int], np.ndarray, optional): The indices of the target atoms to align. These are NOT residue indices

        Returns:
            float: The GDT_TS score between the two protein chains.
        """
        if compute_chain_assignment:
            aligned = self.dockq(target).aligned
        else:
            aligned = self
        from cryonet.libs.structure.metrics import compute_gdt_ts

        gdt_ts = compute_gdt_ts(
            mobile=torch.tensor(
                index_by_atom_name(aligned.atom37_positions[mobile_inds], "CA"),
                dtype=torch.float32,
            ).unsqueeze(0),
            target=torch.tensor(
                index_by_atom_name(target.atom37_positions[target_inds], "CA"),
                dtype=torch.float32,
            ).unsqueeze(0),
            atom_exists_mask=torch.tensor(
                index_by_atom_name(aligned.atom37_mask[mobile_inds], "CA", dim=-1)
                & index_by_atom_name(target.atom37_mask[target_inds], "CA", dim=-1)
            ).unsqueeze(0),
            **kwargs,
        )
        return float(gdt_ts) if gdt_ts.numel() == 1 else gdt_ts.numpy().flatten()

    def dockq(self, native: ProteinComplex):
        # This function uses dockqv2 to compute the DockQ score. Because it does a mapping
        # over all possible chains, it's quite slow. Be careful not to use this in an inference loop
        # or something that requires fast scoring. It defaults to 8 CPUs.

        try:
            pass
        except BaseException:
            raise RuntimeError(
                "DockQ is not installed. Please update your environment."
            )
        self._sanity_check_complexes_are_comparable(native)

        def sanity_check_chain_ids(pc: ProteinComplex):
            ids = []
            for i, chain in enumerate(pc.chain_iter()):
                # if i > len(SINGLE_LETTER_CHAIN_IDS):
                #     raise ValueError("Too many chains to write to PDB file")
                if len(chain.chain_id) > 1:
                    raise ValueError(
                        "We only supports single letter chain IDs for DockQ"
                    )
                ids.append(chain.chain_id)
            if len(set(ids)) != len(ids):
                raise ValueError(f"Duplicate chain IDs in protein complex: {ids}")
            return ids

        sanity_check_chain_ids(self)
        sanity_check_chain_ids(native)

        with TemporaryDirectory() as tdir:
            dir = Path(tdir)
            self.to_pdb(dir / "self.pdb")
            native.to_pdb(dir / "native.pdb")

            output = check_output(["DockQ", dir / "self.pdb", dir / "native.pdb"])
        lines = output.decode().split("\n")

        # Remove the header comments
        start_index = next(
            i for i, line in enumerate(lines) if line.startswith("Model")
        )
        lines = lines[start_index:]

        result = {}
        interfaces = []
        current_interface: dict = {}

        for line in lines:
            line = line.strip()
            if not line:
                continue

            if line.startswith("Model  :"):
                pass  # Tmp pdb file location, it's useless...
            elif line.startswith("Native :"):
                pass  # Tmp pdb file location, it's useless...
            elif line.startswith("Total DockQ"):
                total_dockq_match = re.search(
                    r"Total DockQ over (\d+) native interfaces: ([\d.]+) with (.*) model:native mapping",
                    line,
                )
                if total_dockq_match:
                    result["value"] = float(total_dockq_match.group(2))
                    result["native interfaces"] = int(total_dockq_match.group(1))
                    native_chains, self_chains = total_dockq_match.group(3).split(":")
                    result["mapping"] = dict(zip(native_chains, self_chains))
                else:
                    raise RuntimeError(
                        "Failed to parse DockQ output, maybe your DockQ version is wrong?"
                    )
            elif line.startswith("Native chains:"):
                if current_interface:
                    interfaces.append(current_interface)
                current_interface = {
                    "Native chains": line.split(":")[1].strip().split(", ")
                }
            elif line.startswith("Model chains:"):
                current_interface["Model chains"] = (
                    line.split(":")[1].strip().split(", ")
                )
            elif ":" in line:
                key, value = line.split(":", 1)
                current_interface[key.strip()] = float(value.strip())

        if current_interface:
            interfaces.append(current_interface)

        def parse_dict(d: dict[str, Any]) -> DockQSingleScore:
            return DockQSingleScore(
                native_chains=tuple(d["Native chains"]),  # type: ignore
                DockQ=float(d["DockQ"]),
                interface_rms=float(d["irms"]),
                ligand_rms=float(d["Lrms"]),  # Note the capitalization difference
                fnat=float(d["fnat"]),
                fnonnat=float(d["fnonnat"]),
                clashes=float(d["clashes"]),
                F1=float(d["F1"]),
                DockQ_F1=float(d["DockQ_F1"]),
            )

        inv_mapping = {v: k for k, v in result["mapping"].items()}

        self_chain_map = {c.chain_id: c for c in self.chain_iter()}
        realigned = []
        for chain in native.chain_iter():
            realigned.append(self_chain_map[inv_mapping[chain.chain_id]])

        realigned = ProteinComplex.from_chains(realigned)
        aligner = Aligner(realigned, native)
        realigned = aligner.apply(realigned)

        result = DockQResult(
            total_dockq=result["value"],
            native_interfaces=result["native interfaces"],
            chain_mapping=result["mapping"],
            interfaces={
                (i["Model chains"][0], i["Model chains"][1]): parse_dict(i)
                for i in interfaces
            },
            aligned=realigned,
            aligned_rmsd=aligner.rmsd,
        )

        return result
