from __future__ import annotations

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from typing import Callable, List, Optional, Union

import numpy as np
import torch

from cryonet.np.protein import Protein as AF2_Protein
from cryonet.libs.density.fastfitter import FastFitter
from cryonet.libs.density.fitter import Fitter
from cryonet.libs.density.density import (
    DensityInfo,
    mol_atom_density_np,
    mol_atom_density_th,
    threshold_otsu_auto,
)


def save_density_atomic(den_obj: DensityInfo, out_path: str):
    """Atomically replace a density file on disk."""
    out_abs = os.path.abspath(out_path)
    out_dir = os.path.dirname(out_abs)
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(out_abs)}.",
        suffix=".tmp.mrc",
        dir=out_dir,
    )
    os.close(fd)
    try:
        den_obj.save(tmp_path)
        os.replace(tmp_path, out_abs)
        os.chmod(out_abs, os.stat(out_abs).st_mode | 0o200)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def density_cc(den_exp: DensityInfo, den_sim: DensityInfo, cc_type: str = "pearson") -> float:
    """Calculate map-model correlation between two density objects."""
    assert cc_type in ("pearson", "cosine", "spearman")

    t_ov, m_ov = den_exp.overlap_right(den_sim)
    if cc_type == "pearson":
        return np.corrcoef(np.vstack([t_ov, m_ov]))[0][1].item()
    if cc_type == "cosine":
        return torch.nn.functional.cosine_similarity(t_ov.reshape(1, -1), m_ov.reshape(1, -1)).item()

    import scipy.stats

    return scipy.stats.spearmanr(t_ov[0].numpy(), m_ov[0].numpy())[0]


def protein_to_density(
    prot: AF2_Protein,
    voxel_size: float = 1.0,
    atom_weight: float = 14.0,
    res: float = 3.0,
    datatype: str = "numpy",
) -> DensityInfo:
    """Convert an array-Protein object into a DensityInfo."""
    assert datatype in ("numpy", "torch")

    atom_coords = prot.atom_positions[prot.atom_mask.astype(np.bool_)]
    if datatype == "numpy":
        density, offset = mol_atom_density_np(
            atom_coords,
            atom_weight=atom_weight,
            res=res,
            voxel_size=voxel_size,
        )
    else:
        density, offset = mol_atom_density_th(
            atom_coords,
            atom_weight=atom_weight,
            res=res,
            voxel_size=voxel_size,
        )
    return DensityInfo(density=density, offset=offset, apix=voxel_size, datatype="torch")


def resolve_density_threshold(density, thr: Union[str, float, int, None], default: str = "auto") -> float:
    """Resolve threshold specifiers used by build-time density masking."""
    if thr is None:
        thr = default

    if isinstance(thr, str):
        thr = thr.lower()
        if thr in ("auto", "otsu"):
            return float(threshold_otsu_auto(density))
        if thr == "zero":
            return 0.0
        raise ValueError(f"Unsupported threshold specifier: {thr}")

    if float(thr) == 0.0:
        return float(threshold_otsu_auto(density))
    return float(thr)


def get_cc_for_domain_list(
    den_exp: DensityInfo,
    prot: AF2_Protein,
    domain_list: list,
    resolution: float = 3.0,
    return_dom_prots: bool = False,
    verbose: bool = False,
    cc_type: str = "pearson",
):
    """Calculate density CC for each domain selection on one chain."""
    cc_list: List[float] = []
    do_prot_list: List[AF2_Protein] = []
    for domain in domain_list:
        mask = np.zeros(prot.aatype.shape[0])
        for s, e in domain:
            mask[s : e + 1] = 1.0
        do_prot = prot.filter_by_mask(mask.astype(np.bool_))
        do_prot_list.append(do_prot)
        mol_den = protein_to_density(
            do_prot,
            voxel_size=den_exp.apix,
            atom_weight=14.0,
            res=resolution,
        )
        cc = density_cc(den_exp, mol_den, cc_type=cc_type)
        cc_list.append(cc)
        if verbose:
            do_str = ",".join([f"{s}-{e}" for s, e in domain])
            print(f"Domain CC: {do_str} -- {cc}")

    if return_dom_prots:
        return cc_list, do_prot_list
    return cc_list


def clip_map_with_pdb(
    pdbpath: str,
    mappath: Union[str, DensityInfo],
    outpath: Optional[str],
    *,
    simulate_res: float = 20.0,
    thr: Union[str, float, int] = "auto",
    clip: bool = True,
    save_result: bool = True,
    load_protein: Callable[[str], AF2_Protein],
    protein_to_density_fn: Callable[..., DensityInfo],
):
    """Mask an experimental map with a simulated density from one structure."""
    assert isinstance(thr, (str, int, float)), f"Expect thr is instance of str, float or int, but got {type(thr)}"

    den_exp = deepcopy(mappath) if isinstance(mappath, DensityInfo) else DensityInfo(mappath)
    if den_exp.datatype != "numpy":
        den_exp = den_exp.cpu()
        den_exp.to_numpy()

    prot = load_protein(pdbpath)
    den_sim = protein_to_density_fn(
        prot,
        voxel_size=den_exp.apix,
        atom_weight=14.0,
        res=simulate_res,
    )
    mol_den = den_sim.density
    if isinstance(thr, str):
        thr_lc = thr.lower()
        if thr_lc in ("median", "mean"):
            positive_den = mol_den[mol_den > 0]
            if positive_den.numel() == 0:
                thr = 0.0
            elif thr_lc == "median":
                thr = positive_den.median().item()
            else:
                thr = positive_den.mean().item()
        else:
            thr = resolve_density_threshold(mol_den, thr_lc)
    else:
        thr = resolve_density_threshold(mol_den, thr)
    mol_den[mol_den <= thr] = 0.0
    mol_den[mol_den > thr] = 1.0

    denobj_mol_mask = DensityInfo(density=mol_den, offset=den_sim.offset, apix=den_sim.apix)
    masked_density, masked_offset = den_exp.mask(denobj_mol_mask, keep_origin=False)
    masked_den = DensityInfo(density=masked_density, offset=masked_offset, apix=den_exp.apix)
    if clip:
        masked_den.clip()
    if save_result and outpath:
        masked_den.save(outpath)
    return masked_den


def clip_map_with_box(
    pdbpath,
    mappath: Union[str, DensityInfo],
    outpath: Optional[str],
    *,
    radius=10,
    save_result: bool = True,
    load_protein: Callable[[str], AF2_Protein],
    logger: Optional[Callable[[str], None]] = None,
    warn_logger: Optional[Callable[[str], None]] = None,
):
    """Clip a density map by the CA bounding box of one structure."""
    if logger:
        logger(f"clipping density with pdb box: {pdbpath}")

    den_exp = deepcopy(mappath) if isinstance(mappath, DensityInfo) else DensityInfo(mappath)
    if logger:
        logger(f"original cube: {den_exp.density.shape}")
    den_exp.scale(1)

    prot = load_protein(pdbpath)
    ca_xyz = torch.from_numpy(prot.atom_positions[prot.atom_mask[:, 1].astype(np.bool_), 1]).float()
    min_val, _ = ca_xyz.min(0)
    max_val, _ = ca_xyz.max(0)

    b_min = min_val - radius
    b_max = max_val + radius

    masked_density, masked_offset = den_exp.mask_box(b_min, b_max, keep_origin=False)
    if masked_density.numel() == 0:
        if warn_logger:
            warn_logger("warning!!! zero clipping. ")
        if save_result and outpath and isinstance(mappath, str):
            import shutil

            shutil.copy2(mappath, outpath)
        return den_exp

    masked_den = DensityInfo(density=masked_density, offset=masked_offset, apix=den_exp.apix)
    masked_den.clip()
    if save_result and outpath:
        masked_den.save(outpath)
    if logger:
        logger(f"clipped  cube: {masked_den.density.shape}")
        logger(f"masked box map: {outpath}")
    return masked_den


def erase_map_with_pdb(
    pdbpath,
    mappath: Union[str, DensityInfo],
    outpath: Optional[str],
    *,
    resolution=3.0,
    load_protein: Callable[[str], AF2_Protein],
    protein_to_density_fn: Callable[..., DensityInfo],
    logger: Optional[Callable[[str], None]] = None,
    warn_logger: Optional[Callable[[str], None]] = None,
):
    """Erase density occupied by one structure from the experimental map."""
    if logger:
        logger(f"erasing map with: {pdbpath}")

    den_exp = deepcopy(mappath) if isinstance(mappath, DensityInfo) else DensityInfo(mappath)
    if den_exp.datatype != "numpy":
        den_exp = den_exp.cpu()
        den_exp.to_numpy()

    prot = load_protein(pdbpath)
    denobj_mol = protein_to_density_fn(
        prot,
        voxel_size=den_exp.apix,
        atom_weight=14.0,
        res=resolution,
    )
    mol_den = denobj_mol.density

    mask = mol_den != 0
    thr = (mol_den * mask).sum() / mask.sum()
    mask_one = mol_den < thr
    mask_zer = mol_den >= thr
    mol_den[mask_one] = 1.0
    mol_den[mask_zer] = 0.0

    denobj_mol_mask = DensityInfo(density=mol_den, offset=denobj_mol.offset, apix=denobj_mol.apix)
    masked_density, masked_offset = den_exp.mask(denobj_mol_mask, keep_origin=True)
    if masked_density.numel() == 0:
        if warn_logger:
            warn_logger("warning!!! zero erasing. ")
        return den_exp

    masked_den = DensityInfo(density=masked_density, offset=masked_offset, apix=den_exp.apix)
    if outpath:
        save_density_atomic(masked_den, outpath)
    return masked_den


def fit_one_structure_inprocess(
    map_obj: DensityInfo,
    input_path: str,
    out_path: Optional[str],
    resolution: float,
    *,
    load_complex: Callable[[str], object],
    den_thr: Optional[float] = None,
    topn: Optional[int] = None,
    use_gpu: Optional[bool] = None,
    fitter_fast: Optional[type] = None,
    fitter_base: Optional[type] = None,
    search_res: Optional[float] = None,
    ang_interval: float = 30.0,
    voxel_size: Optional[float] = None,
    num_workers: int = 10,
    local_refine: bool = True,
    local_refine_res: Optional[float] = None,
    local_refine_maxiter: int = 20,
    local_refine_rot: float = 8.0,
    local_refine_shift: float = 16.0,
    refine_pool_size: Optional[int] = None,
    batch_size: int = 64,
    batch_workers: int = 10,
    fast_batch_workers: Optional[int] = None,
    raw_candidates: bool = False,
    raw_refine_pool_size: Optional[int] = None,
    return_candidates: bool = False,
):
    """Run one cryonet.fit docking job in-process."""
    if den_thr is None:
        den_thr = float(resolve_density_threshold(map_obj.density, "auto"))
    eval_map = deepcopy(map_obj)
    if eval_map.datatype == "numpy":
        eval_map.to_torch()

    if use_gpu is None:
        use_gpu = torch.cuda.is_available()
    fitter_fast = FastFitter if fitter_fast is None else fitter_fast
    fitter_base = Fitter if fitter_base is None else fitter_base
    fitter_cls = fitter_fast if use_gpu and os.environ.get("CRYONET_FIT_FAST_FITTER", "1") != "0" else fitter_base
    pc = load_complex(str(input_path))
    fit_topn = int(topn if topn is not None else 1)

    fitter_kwargs = {}
    if fitter_cls is fitter_fast and fast_batch_workers is not None:
        fitter_kwargs["fast_batch_workers"] = max(1, int(fast_batch_workers))

    fitter = fitter_cls(
        map_obj,
        out_path,
        pcomplex=pc,
        eval_den=eval_map,
        res=resolution,
        search_res=float(search_res if search_res is not None else resolution),
        ang_interval=float(ang_interval),
        topn=fit_topn,
        t=float(den_thr),
        voxel_size=float(voxel_size if voxel_size is not None else map_obj.apix),
        gpu=use_gpu,
        num_workers=max(1, int(num_workers)),
        local_refine=bool(local_refine),
        local_refine_res=float(local_refine_res if local_refine_res is not None else resolution),
        local_refine_maxiter=int(local_refine_maxiter),
        local_refine_rot=float(local_refine_rot),
        local_refine_shift=float(local_refine_shift),
        refine_pool_size=refine_pool_size,
        raw_candidates=bool(raw_candidates),
        raw_refine_pool_size=raw_refine_pool_size,
        save_output=bool(out_path),
        **fitter_kwargs,
    )
    oom_error = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
    try:
        if use_gpu:
            fitter.do_batched(batch_size=int(batch_size), max_workers=max(1, int(batch_workers)))
        else:
            fitter.do()
    except oom_error:
        if not use_gpu:
            raise
        torch.cuda.empty_cache()
        retry_kwargs = {}
        if fitter_cls is fitter_fast:
            retry_kwargs["fast_batch_workers"] = 1
        retry_fitter = fitter_cls(
            map_obj,
            out_path,
            pcomplex=pc,
            eval_den=eval_map,
            res=resolution,
            search_res=float(search_res if search_res is not None else resolution),
            ang_interval=float(ang_interval),
            topn=fit_topn,
            t=float(den_thr),
            voxel_size=float(voxel_size if voxel_size is not None else map_obj.apix),
            gpu=use_gpu,
            num_workers=1,
            local_refine=bool(local_refine),
            local_refine_res=float(local_refine_res if local_refine_res is not None else resolution),
            local_refine_maxiter=int(local_refine_maxiter),
            local_refine_rot=float(local_refine_rot),
            local_refine_shift=float(local_refine_shift),
            refine_pool_size=refine_pool_size,
            raw_candidates=bool(raw_candidates),
            raw_refine_pool_size=raw_refine_pool_size,
            save_output=bool(out_path),
            **retry_kwargs,
        )
        retry_fitter.do_batched(
            batch_size=max(8, min(16, int(batch_size) // 4 if int(batch_size) > 16 else int(batch_size))),
            max_workers=1,
        )
        fitter = retry_fitter

    if not fitter.final_list:
        raise RuntimeError(f"cryonet.fit produced no result for {input_path}")
    if return_candidates:
        return [
            {
                **item,
                "corr": float(item.get("corr", 0.0)),
            }
            for item in fitter.final_list
        ]
    best = fitter.final_list[0]
    return best["pc"], float(best.get("corr", 0.0))


def fit_many_structures_parallel(
    map_obj: DensityInfo,
    input_paths: List[str],
    out_paths: Optional[List[Optional[str]]],
    resolution: float,
    *,
    fit_one_fn: Callable[[DensityInfo, str, Optional[str], float], tuple],
    fit_workers: int,
):
    """Run multiple independent fitting jobs, optionally in parallel."""
    if out_paths is None:
        out_paths = [None] * len(input_paths)
    task_count = len(input_paths)
    if task_count == 0:
        return []

    fit_workers = max(1, min(task_count, int(fit_workers)))
    if fit_workers <= 1:
        records = []
        for input_path, out_path in zip(input_paths, out_paths):
            pc, corr = fit_one_fn(map_obj, input_path, out_path, resolution)
            records.append({"input": input_path, "pc": pc, "corr": corr, "out_path": out_path})
        return records

    records = [None] * task_count
    with ThreadPoolExecutor(max_workers=fit_workers) as executor:
        future_to_idx = {
            executor.submit(fit_one_fn, map_obj, input_path, out_path, resolution): idx
            for idx, (input_path, out_path) in enumerate(zip(input_paths, out_paths))
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            pc, corr = future.result()
            records[idx] = {"input": input_paths[idx], "pc": pc, "corr": corr, "out_path": out_paths[idx]}
    return records
