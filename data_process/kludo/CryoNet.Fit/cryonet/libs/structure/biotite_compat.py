from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
from biotite.structure.io.pdb import PDBFile


def _load_module_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _import_legacy_pdbx():
    import biotite

    pdbx_dir = Path(biotite.__file__).resolve().parent / "structure" / "io" / "pdbx"
    file_mod = _load_module_from_path("biotite.structure.io.pdbx.file", pdbx_dir / "file.py")
    convert_path = pdbx_dir / "convert_bak.py"
    if not convert_path.exists():
        raise ImportError(
            "Biotite PDBx import failed and legacy convert_bak.py is unavailable"
        )
    convert_mod = _load_module_from_path(
        "biotite.structure.io.pdbx.convert_bak", convert_path
    )
    return file_mod.PDBxFile, convert_mod.get_structure, convert_mod.set_structure


def _import_pdbx():
    try:
        from biotite.structure.io.pdbx import CIFFile, get_structure, set_structure
    except ModuleNotFoundError as exc:
        if exc.name != "biotite.structure.io.pdbx.legacy":
            raise
        return _import_legacy_pdbx()

    return CIFFile, get_structure, set_structure


def _empty_seq_dict() -> dict[str, np.ndarray]:
    return {
        "seq_chain_id": np.asarray([], dtype=str),
        "seq_res_id": np.asarray([], dtype=np.int64),
        "seq_residue": np.asarray([], dtype=str),
    }


def _normalize_seq_dict(seq_dict: Any) -> dict[str, np.ndarray]:
    if not seq_dict:
        return _empty_seq_dict()

    normalized = _empty_seq_dict()
    for key in normalized:
        if key in seq_dict and seq_dict[key] is not None:
            normalized[key] = np.asarray(seq_dict[key])

    normalized["seq_chain_id"] = normalized["seq_chain_id"].astype(str)
    normalized["seq_residue"] = normalized["seq_residue"].astype(str)
    try:
        normalized["seq_res_id"] = normalized["seq_res_id"].astype(np.int64)
    except (TypeError, ValueError):
        normalized["seq_res_id"] = np.arange(
            1, len(normalized["seq_residue"]) + 1, dtype=np.int64
        )
    return normalized


def _split_structure_result(result: Any) -> tuple[Any, dict[str, np.ndarray]]:
    if isinstance(result, tuple):
        atom_array = result[0]
        seq_dict = result[1] if len(result) > 1 else None
        return atom_array, _normalize_seq_dict(seq_dict)
    return result, _empty_seq_dict()


def _parse_pdb_seqres_lines(lines: list[str]) -> dict[str, np.ndarray]:
    seq_chain_id: list[str] = []
    seq_res_id: list[int] = []
    seq_residue: list[str] = []
    chain_counts: dict[str, int] = {}

    for line in lines:
        if not line.startswith("SEQRES"):
            continue
        chain_id = line[11:13].strip() or line[11:12].strip()
        residues = [residue for residue in line[19:].split() if residue]
        for residue in residues:
            chain_counts[chain_id] = chain_counts.get(chain_id, 0) + 1
            seq_chain_id.append(chain_id)
            seq_res_id.append(chain_counts[chain_id])
            seq_residue.append(residue)

    return _normalize_seq_dict(
        {
            "seq_chain_id": seq_chain_id,
            "seq_res_id": seq_res_id,
            "seq_residue": seq_residue,
        }
    )


def read_pdb_structure(
    path,
    model: int = 1,
    extra_fields: list[str] | tuple[str, ...] | None = None,
):
    pdb_file = PDBFile.read(path)
    result = pdb_file.get_structure(
        model=model,
        extra_fields=[] if extra_fields is None else list(extra_fields),
    )
    atom_array, seq_dict = _split_structure_result(result)
    if len(seq_dict["seq_residue"]) == 0:
        seq_dict = _parse_pdb_seqres_lines(getattr(pdb_file, "lines", []))
    return atom_array, seq_dict


def _get_cif_block(cif_file, data_block: str | None = None):
    if data_block is not None:
        try:
            return cif_file[data_block]
        except Exception:
            pass
    return getattr(cif_file, "block", None)


def _get_cif_category(cif_file, category_name: str, data_block: str | None = None):
    if hasattr(cif_file, "get_category"):
        try:
            category = cif_file.get_category(category_name, data_block)
        except TypeError:
            category = cif_file.get_category(category_name)
        if category is not None:
            return category

    block = _get_cif_block(cif_file, data_block)
    if block is None:
        return None
    return block.get(category_name)


def _category_array(category, keys: list[str], dtype=str):
    if category is None:
        return None
    for key in keys:
        if key in category:
            try:
                value = category[key]
                if hasattr(value, "as_array"):
                    return value.as_array(dtype)
                return np.asarray(value, dtype=dtype)
            except Exception:
                continue
    return None


def _unique_residue_seq_dict(
    chain_ids: np.ndarray,
    residue_ids: np.ndarray,
    residues: np.ndarray,
) -> dict[str, np.ndarray]:
    seq_chain_id: list[str] = []
    seq_res_id: list[int] = []
    seq_residue: list[str] = []
    seen: set[tuple[str, int]] = set()

    for chain_id, residue_id, residue in zip(chain_ids, residue_ids, residues):
        key = (str(chain_id), int(residue_id))
        if key in seen:
            continue
        seen.add(key)
        seq_chain_id.append(key[0])
        seq_res_id.append(key[1])
        seq_residue.append(str(residue))

    return _normalize_seq_dict(
        {
            "seq_chain_id": seq_chain_id,
            "seq_res_id": seq_res_id,
            "seq_residue": seq_residue,
        }
    )


def _parse_cif_seq_dict(
    cif_file,
    data_block: str | None = None,
    use_author_fields: bool = True,
    use_atom_site: bool = False,
) -> dict[str, np.ndarray]:
    atom_site = _get_cif_category(cif_file, "atom_site", data_block)

    if not use_atom_site:
        seq_site = _get_cif_category(cif_file, "pdbx_poly_seq_scheme", data_block)
        if seq_site is not None:
            chain_keys = (
                ["pdb_strand_id", "asym_id"]
                if use_author_fields
                else ["asym_id", "pdb_strand_id"]
            )
            chain_ids = _category_array(seq_site, chain_keys, str)
            residue_ids = _category_array(seq_site, ["seq_id"], int)
            residues = _category_array(seq_site, ["mon_id", "auth_mon_id"], str)
            if chain_ids is not None and residue_ids is not None and residues is not None:
                return _normalize_seq_dict(
                    {
                        "seq_chain_id": chain_ids,
                        "seq_res_id": residue_ids,
                        "seq_residue": residues,
                    }
                )

    if atom_site is None:
        return _empty_seq_dict()

    if use_author_fields:
        chain_keys = ["auth_asym_id", "label_asym_id"]
        residue_id_keys = ["auth_seq_id", "label_seq_id"]
        residue_keys = ["auth_comp_id", "label_comp_id"]
    else:
        chain_keys = ["label_asym_id", "auth_asym_id"]
        residue_id_keys = ["label_seq_id", "auth_seq_id"]
        residue_keys = ["label_comp_id", "auth_comp_id"]

    chain_ids = _category_array(atom_site, chain_keys, str)
    residue_ids = _category_array(atom_site, residue_id_keys, int)
    residues = _category_array(atom_site, residue_keys, str)
    if chain_ids is None or residue_ids is None or residues is None:
        return _empty_seq_dict()
    return _unique_residue_seq_dict(chain_ids, residue_ids, residues)


def read_cif_structure(
    path,
    model: int = 1,
    extra_fields: list[str] | tuple[str, ...] | None = None,
    use_author_fields: bool = True,
    use_atom_site: bool = False,
    data_block: str | None = None,
):
    CIFFile, get_structure, _ = _import_pdbx()
    cif_file = CIFFile.read(str(path)) if isinstance(path, (str, Path)) else path
    kwargs = {
        "model": model,
        "extra_fields": [] if extra_fields is None else list(extra_fields),
        "use_author_fields": use_author_fields,
    }
    try:
        result = get_structure(
            cif_file,
            data_block=data_block,
            use_atom_site=use_atom_site,
            **kwargs,
        )
    except TypeError as exc:
        if "use_atom_site" not in str(exc):
            raise
        result = get_structure(cif_file, data_block=data_block, **kwargs)

    atom_array, seq_dict = _split_structure_result(result)
    if len(seq_dict["seq_residue"]) == 0:
        seq_dict = _parse_cif_seq_dict(
            cif_file,
            data_block=data_block,
            use_author_fields=use_author_fields,
            use_atom_site=use_atom_site,
        )
    return atom_array, seq_dict
