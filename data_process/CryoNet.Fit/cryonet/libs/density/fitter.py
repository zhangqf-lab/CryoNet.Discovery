# Copyright (c) Kui Xu, Tsinghua Univ. All Rights Reserved
# v1.0 2019-11-08
# v1.1 2025-12-11

import concurrent.futures
import os,time,gc
import threading
import random
import string
from collections import OrderedDict
from typing import List, Dict, Tuple, Any
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize

from scipy.ndimage import gaussian_filter, map_coordinates
# from tqdm import tqdm
import hashlib
from copy import deepcopy
import pickle
import math
from skimage.filters import threshold_otsu

from cryonet.libs.density.density import DensityInfo, unify_dims
from cryonet.libs.structure.protein_complex import ProteinComplex
from cryonet import config as cfg



def threshold_otsu_auto(image):
    """
    Auto-detect and apply appropriate Otsu thresholding method.
    Supports both numpy arrays and torch tensors.

    Args:
        image: numpy.ndarray or torch.Tensor

    Returns:
        float: Optimal threshold value
    """
    if isinstance(image, torch.Tensor):
        # Use PyTorch version for GPU/CPU tensors
        # breakpoint()
        if image.is_cuda:
            image = image.cpu()
        image = image.numpy()
    return threshold_otsu(image)

def deduplicate(
    results: list,
    pc_tgt: ProteinComplex,
    topn: int=1,
    found_value: float=0.2, 
) -> Tuple[List[Dict[str, Any]], List[int]]:
    from cryonet.libs.structure.chain_comparison import is_overlap
    
    if not results:
        return [], []

    # is_duplicate = [False] * len(results)
    final_results = []
    final_pcompl  = []
    kept_indices  = []
    i = 0
    res0 = results[i]
    pc_red0 = deepcopy(pc_tgt).apply_tran_degree(res0["real_trans"], res0["angle"])

    final_results.append(res0)
    kept_indices.append(res0["id"])
    final_pcompl.append(pc_red0)
    for i in range(1, len(results)):
        res1 = results[i]
        pc_red1 = deepcopy(pc_tgt).apply_tran_degree(res1["real_trans"], res1["angle"])
        if is_overlap(pc_red1, final_pcompl, found_value=found_value, disable_mp=True):
            continue
        final_results.append(res1)
        kept_indices.append(res1["id"])
        final_pcompl.append(pc_red1)

        if len(final_results) >= topn:
            break
        # # for j in range(i + 1, len(results)):
        # #     if is_duplicate[j]:
        # #         continue
            
        # #     res2 = results[j]

        # #     pc_red2 = deepcopy(pc_tgt).apply_tran_degree(res2["real_trans"], res2["angle"])

        #     if is_two_pdb_overlap(pc_red1, pc_red2, found_value=found_value):
        #         is_duplicate[j] = True

    
    # for i in range(len(results)):
    #     if not is_duplicate[i]:
    #         final_results.append(results[i])
    #         kept_indices.append(results[i]["id"])
            
    return final_results, kept_indices

def deduplicate_v1(
    results: list,
    pc_tgt: ProteinComplex,
    found_value: float=0.2, 
) -> Tuple[List[Dict[str, Any]], List[int]]:
    from cryonet.libs.structure.chain_comparison import is_two_pdb_overlap
    
    if not results:
        return [], []

    is_duplicate = [False] * len(results)

    for i in range(len(results)):
        if is_duplicate[i]:
            continue

        for j in range(i + 1, len(results)):
            if is_duplicate[j]:
                continue
            
            res1 = results[i]
            res2 = results[j]

            pc_red1 = deepcopy(pc_tgt).apply_tran_degree(res1["real_trans"], res1["angle"])
            pc_red2 = deepcopy(pc_tgt).apply_tran_degree(res2["real_trans"], res2["angle"])

            if is_two_pdb_overlap(pc_red1, pc_red2, found_value=found_value):
                is_duplicate[j] = True

    final_results = []
    kept_indices = []
    for i in range(len(results)):
        if not is_duplicate[i]:
            final_results.append(results[i])
            kept_indices.append(results[i]["id"])
            
    return final_results, kept_indices


def deduplicate_v0(
    results: list,
    score_tolerance: float = 1e-3,
    rot_tolerance_deg: float = 1.0
) -> Tuple[List[Dict[str, Any]], List[int]]:
    
    if not results:
        return [], []

    is_duplicate = [False] * len(results)

    for i in range(len(results)):
        if is_duplicate[i]:
            continue

        for j in range(i + 1, len(results)):
            if is_duplicate[j]:
                continue
            
            res1 = results[i]
            res2 = results[j]

            trans_similar = (res1["vox_trans"] == res2["vox_trans"])
            score_similar = abs(res1["score"] - res2["score"]) < score_tolerance
            # print("trans_similar: ", trans_similar)
            # print("score_similar: ", score_similar)

            if trans_similar and score_similar:
                try:
                    r1 = R.from_euler('xyz', res1["angle"], degrees=True)
                    r2 = R.from_euler('xyz', res2["angle"], degrees=True)
                    
                    diff_rotation = r1.inv() * r2
                    angular_distance_deg = diff_rotation.magnitude() * 180 / np.pi
                    # print("angular_distance_deg: ", angular_distance_deg)
                    
                    if angular_distance_deg < rot_tolerance_deg:
                        is_duplicate[j] = True

                except Exception as e:
                    print(f"Error (index {i} and {j}): {e}")

    final_results = []
    kept_indices = []
    for i in range(len(results)):
        if not is_duplicate[i]:
            final_results.append(results[i])
            kept_indices.append(results[i]["id"])
            
    return final_results, kept_indices


def euler_to_mtx(ang):
    """
    Convert Euler angles to a rotation matrix.

    Args:
        ang: Euler angles [alpha, beta, gamma].

    Returns:
        torch.Tensor: Rotation matrix.

    """
    import torch

    (sin_a, sin_b, sin_c), (cos_a, cos_b, cos_c) = torch.sin(ang), torch.cos(ang)
    one = torch.ones_like(ang[0])
    zero = torch.zeros_like(ang[0])

    mtx_z = torch.stack((cos_c, -sin_c, zero, sin_c, cos_c, zero, zero, zero, one)).reshape(3, 3)
    mtx_y = torch.stack((cos_b, zero, sin_b, zero, one, zero, -sin_b, zero, cos_b)).reshape(3, 3)
    mtx_x = torch.stack((one, zero, zero, zero, cos_a, -sin_a, zero, sin_a, cos_a)).reshape(3, 3)

    return mtx_z @ mtx_y @ mtx_x


def get_score(ref_map, tgt_map_data, tgt_map_vec, trans):
    # print("Calculating score...")
    # breakpoint()
    ave1 = ref_map.ave
    ave2 = np.mean(tgt_map_data[tgt_map_data > 0])

    std1 = ref_map.std
    std2 = np.linalg.norm(tgt_map_data[tgt_map_data > 0])

    pstd1 = ref_map.std_norm_ave
    pstd2 = np.linalg.norm(tgt_map_data[tgt_map_data > 0] - ave2)

    ref_map_data = ref_map.new_data
    ref_map_vec = ref_map.vec

    dim = ref_map_data.shape[0]
    total = 0

    t = np.array(trans)
    if trans[0] > 0.5 * dim:
        t[0] -= dim
    if trans[1] > 0.5 * dim:
        t[1] -= dim
    if trans[2] > 0.5 * dim:
        t[2] -= dim

    target_pos = np.array(
        np.meshgrid(
            np.arange(dim),
            np.arange(dim),
            np.arange(dim),
        )
    ).T.reshape(-1, 3)

    search_pos = target_pos + t

    total += np.count_nonzero(ref_map_data[target_pos[:, 0], target_pos[:, 1], target_pos[:, 2]])

    combined_arr = np.hstack((target_pos, search_pos))

    combined_arr = combined_arr[
        (combined_arr[:, 3] >= 0)
        & (combined_arr[:, 4] >= 0)
        & (combined_arr[:, 5] >= 0)
        & (combined_arr[:, 3] < dim)
        & (combined_arr[:, 4] < dim)
        & (combined_arr[:, 5] < dim)
    ]

    target_pos = combined_arr[:, 0:3]
    search_pos = combined_arr[:, 3:6]

    d1 = ref_map_data[target_pos[:, 0], target_pos[:, 1], target_pos[:, 2]]
    d2 = tgt_map_data[search_pos[:, 0], search_pos[:, 1], search_pos[:, 2]]

    d1 = np.where(d1 <= 0, 0.0, d1)  # trim negative values
    d2 = np.where(d2 <= 0, 0.0, d1)  # trim negative values

    pd1 = np.where(d1 <= 0, 0.0, d1 - ave1)  # trim negative values
    pd2 = np.where(d2 <= 0, 0.0, d2 - ave2)  # trim negative values

    cc = np.sum(np.multiply(d1, d2))  # cross correlation
    pcc = np.sum(np.multiply(pd1, pd2))  # Pearson cross correlation

    target_zero_mask = ref_map_data[target_pos[:, 0], target_pos[:, 1], target_pos[:, 2]] == 0
    target_non_zero_mask = ref_map_data[target_pos[:, 0], target_pos[:, 1], target_pos[:, 2]] > 0
    search_non_zero_mask = tgt_map_data[search_pos[:, 0], search_pos[:, 1], search_pos[:, 2]] > 0
    search_non_zero_count = np.count_nonzero(np.multiply(target_zero_mask, search_non_zero_mask))
    total += search_non_zero_count

    trimmed_target_vec = ref_map_vec[target_pos[:, 0], target_pos[:, 1], target_pos[:, 2]]
    Nm = np.count_nonzero(np.multiply(target_non_zero_mask, search_non_zero_mask))
    overlap = float(Nm) / float(total)
    cc = cc / (std1 * std2)  # cross correlation
    pcc = pcc / (pstd1 * pstd2)  # Pearson cross correlation

    sco_arr = np.zeros_like(tgt_map_data)

    if tgt_map_vec is not None:
        trimmed_search_vec = tgt_map_vec[search_pos[:, 0], search_pos[:, 1], search_pos[:, 2]]


        sco = np.einsum("ij,ij->i", trimmed_target_vec, trimmed_search_vec)
        sco_arr[search_pos[:, 0], search_pos[:, 1], search_pos[:, 2]] = sco
        sco_sum = np.sum(sco_arr)

    
        dot = sco_sum
    
    else:
        dot = None
    return sco_arr, overlap, cc, pcc, Nm, total, dot

def file_md5(file_path):
    md5_hash = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            md5_hash.update(chunk)
    return md5_hash.hexdigest()

def obj_md5(obj):
    obj_bytes = pickle.dumps(obj)
    return hashlib.md5(obj_bytes).hexdigest()

class Fitter:
    _REF_MAP_CACHE = OrderedDict()
    _REF_FFT_CACHE = OrderedDict()
    _REF_CACHE_LOCK = threading.Lock()
    _REF_CACHE_LIMIT = max(1, int(os.environ.get("CRYONET_FIT_REF_CACHE_LIMIT", "8")))

    def __init__(
            self,
            ref_path,
            out_path=None,
            tgt_path=None,
            t=None,
            bw=8,
            voxel_size=2,
            res=4.0,
            search_res=None,
            ang_interval=15,# default 30
            remove_dup=True,
            ldp_path=None,
            backbone_path=None,
            input_pdb=None,
            num_workers=8,
            gpu=True,
            topn=1,
            outdir=None,
            save_mrc=False,
            save_output=True,
            alpha=None,
            confine_angles=None,
            save_vec=False,
            score=None,
            pcomplex=None,
            eval_den=None,
            local_refine=True,
            local_refine_res=None,
            local_refine_maxiter=80,
            local_refine_rot=8.0,
            local_refine_shift=16.0,
            refine_pool_size=None,
            raw_candidates=False,
            raw_refine_pool_size=None,
    ):


        self.ref_path = ref_path
        self.tgt_path = tgt_path
        self.out_path = out_path
        self.thr = t
        self.thr_tgt = 0
        self.res = res
        self.search_res = res if search_res is None else search_res
        self.bw = bw
        self.voxel_size = voxel_size
        self.ang_interval = ang_interval
        self.remove_dup = remove_dup
        self.ldp_path = ldp_path
        self.backbone_path = backbone_path
        self.input_pdb = input_pdb
        self.num_workers = num_workers
        self.batch_workers = max(1, int(os.environ.get("CRYONET_FIT_BATCH_WORKERS", "1")))
        self.batch_size = max(1, int(os.environ.get("CRYONET_FIT_BATCH_SIZE", "64")))
        self.gpu = gpu
        self.topn = topn
        self.refine_pool_size = max(self.topn, int(refine_pool_size)) if refine_pool_size is not None else self.topn
        self.outdir = outdir
        self.save_mrc = save_mrc
        self.save_output = save_output
        self.save_vec = save_vec
        self.angle_comb = []
        self.local_refine = local_refine
        self.local_refine_res = self.res if local_refine_res is None else local_refine_res
        self.local_refine_maxiter = max(0, int(local_refine_maxiter))
        self.local_refine_rot = float(local_refine_rot)
        self.local_refine_shift = float(local_refine_shift)
        self.raw_candidates = bool(raw_candidates)
        self.raw_refine_pool_size = None if raw_refine_pool_size is None else int(raw_refine_pool_size)

        self.result_list = None
        self.refined_list = None
        self.final_list = None
        self.score_ave = None
        self.score_std = None
        self.alpha = alpha
        self.confine_angles = confine_angles
        self.start_time = time.time()
        self._ref_cache_key = None
        self._ref_fft_cache_key = None
        self.fast_target_search = os.environ.get("CRYONET_FIT_FAST_TARGET", "0") == "1"
        self.discovery_scoring = os.environ.get("CRYONET_FIT_DISCOVERY") == "1"
        self._tgt_map_is_fast = False

        if type(self.ref_path) is str:
            self.den_exp = DensityInfo(self.ref_path, datatype='numpy')
        else:
            self.den_exp = self.ref_path
        if eval_den is None:
            self.eval_den = deepcopy(self.den_exp)
            if self.eval_den.datatype == "numpy":
                self.eval_den.to_torch()
        else:
            self.eval_den = eval_den
        if pcomplex is None:
            if tgt_path is None:
                raise Exception("Either tgt_path must be provided")
            else:
                self.pc_tgt =  ProteinComplex.from_file(tgt_path)
        else:
            self.pc_tgt = pcomplex

        # self.mappath_md5 = file_md5(self.ref_path)

        # self.mappath_thr = f"/tmp/{self.mappath_md5}.thr"

        self.set_device()
        self.get_thr()
        self.set_map()

        self.ldp_recall_mode = (ldp_path is not None) and (backbone_path is not None)
        
        # init rotation grid
        self.search_pos_grid = (
            np.mgrid[
            0: self.tgt_map.new_dim,
            0: self.tgt_map.new_dim,
            0: self.tgt_map.new_dim,
            ]
            .reshape(3, -1)
            .T
        )

        # calculate combination of rotation angles
        self._calc_angle_comb()
        self.total_rotations = len(self.angle_comb)


        self.ref_map_fft_list = self._get_or_init_ref_fft_list()
            
        # ldp recall mode init
        if self.ldp_recall_mode:
            assert self.gpu, "LDP recall mode only works with GPU"

            # get atom coords from ldp
            ldp_atoms = []
            with open(ldp_path) as f:
                for line in f:
                    if line.startswith("ATOM"):
                        ldp_atoms.append(np.array((float(line[30:38]), float(line[38:46]), float(line[46:54]))))

            assert len(ldp_atoms) > 0, "No points found in LDP file."
            self.ldp_atoms = torch.from_numpy(np.array(ldp_atoms)).to(self.device)

            # get ca atoms from backbone
            backbone_ca = []
            with open(backbone_path) as f:
                for line in f:
                    # filter only CA and P atoms for protein and nucleotide backbone
                    if line.startswith("ATOM") and (line[12:16].strip() == "CA" or line[12:16].strip() == "P"):
                        backbone_ca.append(np.array((float(line[30:38]), float(line[38:46]), float(line[46:54]))))

            assert len(backbone_ca) > 0, "No CA atoms found in backbone file."
            self.backbone_ca = torch.from_numpy(np.array(backbone_ca)).to(self.device)
        if self.gpu:
            # move everything to GPU
            self.tgt_map.new_data_gpu = torch.from_numpy(self.tgt_map.new_data).to(self.device, non_blocking=True)
            self.tgt_map.vec_gpu = torch.from_numpy(self.tgt_map.vec).to(self.device, non_blocking=True)
            self.tgt_map.search_pos_grid_gpu = torch.from_numpy(self.search_pos_grid).to(self.device, non_blocking=True)

            self.ref_map_fft_list_gpu = self._get_or_init_ref_fft_list_gpu()

            # Pre-allocate zero and one tensors to avoid repeated creation
            self._zero_tensor = torch.tensor([0], device=self.device, dtype=torch.float32)
            self._one_tensor = torch.tensor([1], device=self.device, dtype=torch.float32)
            self._prepare_sparse_target()

        else:
            import pyfftw.config

            pyfftw.config.PLANNER_EFFORT = "FFTW_MEASURE"
            # Discovery parallelizes across candidates and uses one FFT thread.
            pyfftw.config.NUM_THREADS = 1 if self.discovery_scoring else max((os.cpu_count() or 1) - 2, 2)

    @classmethod
    def _cache_get(cls, cache, key):
        with cls._REF_CACHE_LOCK:
            value = cache.get(key)
            if value is not None:
                cache.move_to_end(key)
            return value

    @classmethod
    def _cache_put(cls, cache, key, value):
        with cls._REF_CACHE_LOCK:
            cache[key] = value
            cache.move_to_end(key)
            while len(cache) > cls._REF_CACHE_LIMIT:
                cache.popitem(last=False)

    def _build_ref_source_key(self):
        ref_path = getattr(self.den_exp, "path", None)
        if ref_path:
            ref_path = os.path.realpath(ref_path)
            if os.path.exists(ref_path):
                stat = os.stat(ref_path)
                return ("file", ref_path, stat.st_mtime_ns, stat.st_size)
            return ("file", ref_path, None, None)
        density = getattr(self.den_exp, "density", None)
        return ("memory", id(density), getattr(density, "shape", None))

    def _build_ref_map_cache_key(self):
        return (
            self._build_ref_source_key(),
            round(float(self.thr), 6),
            round(float(self.voxel_size), 6),
            round(float(self.bw), 6),
            int(self.ref_map.new_dim),
        )

    def _build_ref_fft_cache_key(self):
        return self._ref_cache_key

    def _capture_ref_map_state(self):
        return {
            "new_dim": self.ref_map.new_dim,
            "new_width": self.ref_map.new_width,
            "new_cent": self.ref_map.new_cent,
            "new_orig": self.ref_map.new_orig,
            "new_data": self.ref_map.new_data,
            "vec": self.ref_map.vec,
            "new_ss_data": getattr(self.ref_map, "new_ss_data", None),
            "dsum": self.ref_map.dsum,
            "Nact": self.ref_map.Nact,
            "ave": self.ref_map.ave,
            "std": self.ref_map.std,
            "std_norm_ave": self.ref_map.std_norm_ave,
        }

    def _restore_ref_map_state(self, cached_state):
        self.ref_map.new_dim = cached_state["new_dim"]
        self.ref_map.new_width = cached_state["new_width"]
        self.ref_map.new_cent = cached_state["new_cent"]
        self.ref_map.new_orig = cached_state["new_orig"]
        self.ref_map.new_data = cached_state["new_data"]
        self.ref_map.vec = cached_state["vec"]
        self.ref_map.new_ss_data = cached_state["new_ss_data"]
        self.ref_map.dsum = cached_state["dsum"]
        self.ref_map.Nact = cached_state["Nact"]
        self.ref_map.ave = cached_state["ave"]
        self.ref_map.std = cached_state["std"]
        self.ref_map.std_norm_ave = cached_state["std_norm_ave"]

    def _get_or_init_ref_fft_list(self):
        self._ref_fft_cache_key = self._build_ref_fft_cache_key()
        cached_fft = self._cache_get(self._REF_FFT_CACHE, self._ref_fft_cache_key)
        if cached_fft is not None:
            return list(cached_fft)

        ref_x_real = self.ref_map.vec[:, :, :, 0]
        ref_y_real = self.ref_map.vec[:, :, :, 1]
        ref_z_real = self.ref_map.vec[:, :, :, 2]
        ref_x_fourier = np.conj(np.fft.rfftn(ref_x_real))
        ref_y_fourier = np.conj(np.fft.rfftn(ref_y_real))
        ref_z_fourier = np.conj(np.fft.rfftn(ref_z_real))
        fft_list = [ref_x_fourier, ref_y_fourier, ref_z_fourier]

        self._cache_put(self._REF_FFT_CACHE, self._ref_fft_cache_key, tuple(fft_list))
        return list(fft_list)

    def _get_or_init_ref_fft_list_gpu(self):
        return [torch.from_numpy(fft_arr).to(self.device, non_blocking=True) for fft_arr in self.ref_map_fft_list]

    def _resample_density_info(self, den_info, fast=False):
        if not fast:
            den_info.resample_and_vec(dreso=self.bw)
            return

        src_dims = np.array((den_info.xdim, den_info.ydim, den_info.zdim))
        sigma = self.bw / (np.pi * den_info.xwidth)
        src_data = den_info.density.astype(np.float32)
        new_dim = den_info.new_dim
        dest_coords = np.mgrid[0:new_dim, 0:new_dim, 0:new_dim].astype(np.float32)

        src_x = (dest_coords[0] * den_info.new_width + den_info.new_orig[0] - den_info.offset[0]) / den_info.xwidth
        src_y = (dest_coords[1] * den_info.new_width + den_info.new_orig[1] - den_info.offset[1]) / den_info.xwidth
        src_z = (dest_coords[2] * den_info.new_width + den_info.new_orig[2] - den_info.offset[2]) / den_info.xwidth

        valid_mask = (
            (src_x >= 0) & (src_x < src_dims[0]) &
            (src_y >= 0) & (src_y < src_dims[1]) &
            (src_z >= 0) & (src_z < src_dims[2])
        )

        smoothed_data = gaussian_filter(src_data, sigma=sigma, mode='constant', cval=0.0)
        src_x_int = np.clip(np.round(src_x).astype(np.int32), 0, src_dims[0] - 1)
        src_y_int = np.clip(np.round(src_y).astype(np.int32), 0, src_dims[1] - 1)
        src_z_int = np.clip(np.round(src_z).astype(np.int32), 0, src_dims[2] - 1)

        dest_data = np.zeros((new_dim, new_dim, new_dim), dtype=np.float32)
        valid_x = src_x_int[valid_mask]
        valid_y = src_y_int[valid_mask]
        valid_z = src_z_int[valid_mask]
        dest_data[valid_mask] = smoothed_data[valid_x, valid_y, valid_z]

        grad_y, grad_x, grad_z = np.gradient(smoothed_data)
        dest_vec = np.zeros((new_dim, new_dim, new_dim, 3), dtype=np.float32)
        dest_vec[..., 0][valid_mask] = grad_x[valid_x, valid_y, valid_z]
        dest_vec[..., 1][valid_mask] = grad_y[valid_x, valid_y, valid_z]
        dest_vec[..., 2][valid_mask] = grad_z[valid_x, valid_y, valid_z]

        vec_norm = np.linalg.norm(dest_vec, axis=3, keepdims=True)
        vec_norm[vec_norm == 0] = 1.0
        dest_vec = dest_vec / vec_norm
        dest_data[np.isnan(dest_data)] = 0.0
        dest_vec[np.isnan(dest_vec)] = 0.0

        positive_mask = dest_data > 0
        if np.any(positive_mask):
            ave = np.mean(dest_data[positive_mask])
            std = np.linalg.norm(dest_data[positive_mask])
            std_norm_ave = np.linalg.norm(dest_data[positive_mask] - ave)
        else:
            ave = 0.0
            std = 0.0
            std_norm_ave = 0.0

        den_info.new_data = dest_data
        den_info.vec = dest_vec
        den_info.new_ss_data = None
        den_info.dsum = np.sum(dest_data)
        den_info.Nact = np.count_nonzero(dest_data)
        den_info.ave = ave
        den_info.std = std
        den_info.std_norm_ave = std_norm_ave

    def _refresh_target_gpu_buffers(self):
        if hasattr(self.tgt_map, 'new_data_gpu'):
            del self.tgt_map.new_data_gpu
        if hasattr(self.tgt_map, 'vec_gpu'):
            del self.tgt_map.vec_gpu
        if hasattr(self.tgt_map, 'search_pos_grid_gpu'):
            del self.tgt_map.search_pos_grid_gpu

        self.tgt_map.new_data_gpu = torch.from_numpy(self.tgt_map.new_data).to(self.device, non_blocking=True)
        self.tgt_map.vec_gpu = torch.from_numpy(self.tgt_map.vec).to(self.device, non_blocking=True)
        self.tgt_map.search_pos_grid_gpu = torch.from_numpy(self.search_pos_grid).to(self.device, non_blocking=True)
        self._prepare_sparse_target()

    def _ensure_accurate_target_map(self):
        if not self._tgt_map_is_fast:
            return
        self._resample_density_info(self.tgt_map, fast=False)
        self._tgt_map_is_fast = False
        if self.gpu:
            self._refresh_target_gpu_buffers()


    def set_device(self):
        if self.gpu :
            torch.set_grad_enabled(False)
            if not torch.cuda.is_available():
                raise ValueError("GPU is specified but CUDA is not available.")
            else:
                self.device = torch.device(f"cuda:0")
                # print(f"Using GPU for CUDA acceleration. GPU Name: {torch.cuda.get_device_name(0)}")
        else:
            # print("Using FFTW3 for CPU.")
            self.device = torch.device("cpu")

    def set_map(self):
        rand_str = "".join(random.choices(string.ascii_letters + string.digits, k=8))
        # simulate the map at target resolution
        # sim_map_path = os.path.join(tempfile.gettempdir(), f"simu_map_{rand_str}.mrc")
        den_mol = self.pc_tgt.to_density(full_atom=True, resolution=self.search_res, voxel_size=self.den_exp.voxel_size, device='cpu')
        # den_mol.save(sim_map_path)
        # assert os.path.exists(sim_map_path), "Failed to create simulated map from structure."
        # self.tgt_path = sim_map_path
        # breakpoint()
        self.tgt_map = den_mol
        # self.tgt_map.to_numpy()
        # Keep the original density untouched for final scoring/local refinement.
        # The search map below is thresholded, boxed and resampled in-place.
        self.ref_map = deepcopy(self.den_exp)
        self.ref_map.set_vox_size(thr=self.thr, voxel_size=self.voxel_size) 
        self.tgt_map.set_vox_size(thr=self.thr_tgt, voxel_size=self.voxel_size)

        unify_dims([self.ref_map, self.tgt_map], voxel_size=self.voxel_size)

        self._ref_cache_key = self._build_ref_map_cache_key()
        cached_ref_map = self._cache_get(self._REF_MAP_CACHE, self._ref_cache_key)
        if cached_ref_map is None:
            self._resample_density_info(self.ref_map, fast=False)
            self._cache_put(self._REF_MAP_CACHE, self._ref_cache_key, self._capture_ref_map_state())
        else:
            self._restore_ref_map_state(cached_ref_map)
        self._resample_density_info(self.tgt_map, fast=self.fast_target_search)
        self._tgt_map_is_fast = self.fast_target_search
    
    def get_thr(self):
        if self.thr is None:
            # self.thr = max(self.den_exp.meanpns(3), 0)
            self.thr = threshold_otsu_auto(self.den_exp.density)

        if cfg.DEBUG and os.environ.get("CRYONET_FIT_VERBOSE_FITTER", "0") == "1":
            # self.t=2.88
            print(f"using thr: {self.thr}")
            
    # def save_best_thr(self, thr_best):
    #     if thr_best is not None:
    #         self.thr_best = thr_best
    #         with open(self.mappath_thr, 'w') as f:
    #             f.write(str(self.thr_best))

    
    def do(self):
        if self.gpu:
            return self.do_batched(batch_size=self.batch_size, max_workers=self.batch_workers)

        # if cfg.DEBUG:
        #     print(f"###Start Searching {len(self.angle_comb)} ###")
        self.result_list = []
        # import multiprocessing
        # multiprocessing.set_start_method('spawn', force=True)
        # self.num_workers = 0
        if cfg.DEBUG:
            print("###Start Searching")

        # Use ProcessPoolExecutor for CPU-only tasks to avoid GIL
        # Use ThreadPoolExecutor for GPU tasks (avoid CUDA context issues)
        if self.gpu:
            executor_class = concurrent.futures.ThreadPoolExecutor
        else:
            executor_class = concurrent.futures.ProcessPoolExecutor

        with executor_class(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(
                    self._rot_and_search_fft,
                    rot_ang,
                    False,
                ): rot_ang
                for rot_ang in self.angle_comb
            }
            # Stable sorting below uses the first submitted rotation to break
            # exact score ties in Discovery, independent of worker scheduling.
            completed = futures if self.discovery_scoring else concurrent.futures.as_completed(futures)
            for i, future in enumerate(completed):
                result = future.result()
                result['id'] = i
                self.result_list.append(result)
            del futures
            gc.collect()

        # sort the result list
        self.result_list.sort(key=lambda x: x["score"], reverse=True)

        # self.score_ave, self.score_std = self._print_result_stats(self.result_list, return_stats=True)
        # remove duplicates
        if self.remove_dup:
            self._remove_dup_results(self.refine_pool_size)

        # calculate ldp recall if specified
        if self.ldp_recall_mode:
            self._calc_ldp_recall(self.result_list, sort=True)
            # print()
        if self.ang_interval >= 5:
            self.refine(2, self.refine_pool_size, sort_by_ldp_recall=self.ldp_recall_mode)

        if self.refined_list:
            self.final_list = self.refined_list[: self.topn]
        else:
            self.final_list = self.result_list[: self.topn]
        # self._retrieve_data(self.final_list)
        self._save_topn_pdb()
        self._print_result_stats(self.final_list)


        # print individual stats
        for i, item in enumerate(self.final_list):
            self._print_result_item(item, i)

        if cfg.DEBUG: 
            corr_value = self.final_list[0]['corr'] if self.final_list and 'corr' in self.final_list[0] else 'N/A'
            end_time = time.time()
            duration = end_time - self.start_time
            print(f"Completed process: corr: {corr_value:.3f}, duration: {duration:.2f}s at {time.strftime('%H:%M:%S')}")
        self.cleanup()

    def do_local(self):
        # if cfg.DEBUG:
        #     print(f"###Start Searching {len(self.angle_comb)} ###")
        self.result_list = []
        # import multiprocessing
        # multiprocessing.set_start_method('spawn', force=True)
        # self.num_workers = 0
        if cfg.DEBUG:
            print("###Start Searching")

        # Use ProcessPoolExecutor for CPU-only tasks to avoid GIL
        # Use ThreadPoolExecutor for GPU tasks (avoid CUDA context issues)
        
        item={
            'score': 0.1,
            'angle': np.array([0.0, 0.0, 0.0]), # fix by huangfuyao
            'vox_trans': np.array([0.0, 0.0, 0.0]),
            'real_trans': np.array([0.0, 0.0, 0.0]),
            'id': 0
        }
        self.result_list = []
        self.result_list.append(item)
        time0 = time.time()
        self.refine(1, self.topn, sort_by_ldp_recall=self.ldp_recall_mode)
        self.result_list = self.refined_list 
        print(f'refined_list 1:{self.refined_list}')
        time1 = time.time()
        print(f'time 1:{time1 - time0}')
        self.refine(0.05, self.topn, sort_by_ldp_recall=self.ldp_recall_mode, bound=0.5)
        print(f'refined_list 2:{self.refined_list}')
        time2 = time.time()
        print(f'time 2:{time2 - time1}')
        if self.refined_list:
            self.final_list = self.refined_list[: self.topn]
        else:
            self.final_list = self.result_list[: self.topn]
        # self._retrieve_data(self.final_list)
        self._save_topn_pdb()
        self._print_result_stats(self.final_list)   


        # print individual stats
        for i, item in enumerate(self.final_list):
            self._print_result_item(item, i)

        if cfg.DEBUG: 
            corr_value = self.final_list[0]['corr'] if self.final_list and 'corr' in self.final_list[0] else 'N/A'
            end_time = time.time()
            duration = end_time - self.start_time
            print(f"Completed process: corr: {corr_value:.3f}, duration: {duration:.2f}s at {time.strftime('%H:%M:%S')}")
        self.cleanup()


    def cleanup(self):
        if hasattr(self, 'tgt_map'):
            if hasattr(self.tgt_map, 'new_data_gpu'): del self.tgt_map.new_data_gpu
            if hasattr(self.tgt_map, 'vec_gpu'): del self.tgt_map.vec_gpu
            if hasattr(self.tgt_map, 'search_pos_grid_gpu'): del self.tgt_map.search_pos_grid_gpu
        if hasattr(self, '_tgt_nz_pos'): del self._tgt_nz_pos
        if hasattr(self, '_tgt_nz_data'): del self._tgt_nz_data
        if hasattr(self, '_tgt_nz_vec'): del self._tgt_nz_vec
        if hasattr(self, '_tgt_cent'): del self._tgt_cent
        
        if hasattr(self, 'ref_map_fft_list_gpu'):
            self.ref_map_fft_list_gpu.clear()
            
        if hasattr(self, 'result_list') and self.result_list is not None:
            for res in self.result_list:
                # res.pop('data', None)
                res.pop('vec', None)
                res.pop('score_arr', None)
            self.result_list.clear()

        if hasattr(self, 'pc_tgt'):  del self.pc_tgt
        if hasattr(self, 'eval_den'): del self.eval_den
        if hasattr(self, 'ref_map'): del self.ref_map
        if hasattr(self, 'tgt_map'): del self.tgt_map

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def refine(self, ang_interval, top_n, sort_by_ldp_recall=False, bound=10):
        self.refined_list = []
        top_n_list = self.result_list[:top_n]
        # ang_interval = 1
        # for result in tqdm(top_n_list, desc="Refining Top N", position=0):
        for result in top_n_list:
            # compose angle list using the interval
            x_list = np.arange(result["angle"][0] - bound, result["angle"][0] + bound + ang_interval, ang_interval)
            y_list = np.arange(result["angle"][1] - bound, result["angle"][1] + bound + ang_interval, ang_interval)
            z_list = np.arange(result["angle"][2] - bound, result["angle"][2] + bound + ang_interval, ang_interval)
            curr_refine_ang_list = np.array(np.meshgrid(x_list, y_list, z_list)).T.reshape(-1, 3).astype(np.float32)

            # make sure the angles are in the range of 0-360
            curr_refine_ang_list[curr_refine_ang_list < 0] += 360
            curr_refine_ang_list[curr_refine_ang_list > 360] -= 360

            if self.gpu:
                curr_result_list = self._search_angles_batched(curr_refine_ang_list)
            else:
                curr_result_list = []
                executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers)
                futures = {
                    executor.submit(
                        self._rot_and_search_fft,
                        rot_ang,
                        False,
                    ): rot_ang
                    for rot_ang in curr_refine_ang_list
                }

                # Match the coarse-search tie rule in the angular refinement.
                completed = futures if self.discovery_scoring else concurrent.futures.as_completed(futures)
                for i, future in enumerate(completed):
                    result = future.result()
                    result['id'] = i
                    curr_result_list.append(result)
                executor.shutdown(wait=True)
            if self.ldp_recall_mode:
                self._calc_ldp_recall(curr_result_list, progress_bar=False)
            if sort_by_ldp_recall and self.ldp_recall_mode:
                self.refined_list.append(max(curr_result_list, key=lambda x: x["ldp_recall"]))
            else:
                self.refined_list.append(max(curr_result_list, key=lambda x: x["score"]))
        # sort the refined list
        if sort_by_ldp_recall and self.ldp_recall_mode:
            self.refined_list.sort(key=lambda x: x["ldp_recall"], reverse=True)
        else:
            self.refined_list.sort(key=lambda x: x["score"], reverse=True)

    def _search_angles_batched(self, angle_list):
        if len(angle_list) == 0:
            return []

        rot_matrices = self._batch_euler_to_matrix(np.asarray(angle_list, dtype=np.float32))
        n_rotations = len(rot_matrices)
        batch_size = max(1, min(self._effective_batch_size(self.batch_size, self.batch_workers), n_rotations))
        num_batches = (n_rotations + batch_size - 1) // batch_size
        num_workers = max(1, min(self.batch_workers, num_batches, os.cpu_count() or 1))
        num_workers = self._effective_batch_workers(num_workers, batch_size)

        if num_workers == 1:
            results = []
            for batch_start in range(0, n_rotations, batch_size):
                batch_end = min(batch_start + batch_size, n_rotations)
                results.extend(
                    self._process_rotation_batch(
                        rot_matrices[batch_start:batch_end],
                        angle_list[batch_start:batch_end],
                        batch_start,
                    )
                )
            return results

        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            future_to_batch = {}
            for batch_start in range(0, n_rotations, batch_size):
                batch_end = min(batch_start + batch_size, n_rotations)
                future = executor.submit(
                    self._process_rotation_batch,
                    rot_matrices[batch_start:batch_end],
                    angle_list[batch_start:batch_end],
                    batch_start,
                )
                future_to_batch[future] = batch_start

            for future in concurrent.futures.as_completed(future_to_batch):
                results.extend(future.result())

        return results


    def _save_topn_pdb(self):
        for i, item in enumerate(self.final_list):
            pc_red, cc, local_info = self.materialize_result(item)
            self.final_list[i]["pc"] = pc_red
            self.final_list[i]["corr"] = cc
            if local_info is not None:
                self.final_list[i]["local_refine"] = local_info
            if self.save_output and self.out_path:
                if i == 0:
                    pc_red.to_pdb(self.out_path)
                else:
                    stem, suffix = os.path.splitext(self.out_path)
                    pc_red.to_pdb(f"{stem}_{i}{suffix}")
            gc.collect()
        self.final_list.sort(key=lambda x: x.get("corr", float("-inf")), reverse=True)

    def materialize_result(self, item, *, local_refine=None):
        real_trans = np.asarray(item["real_trans"], dtype=np.float32)
        angle = np.asarray(item["angle"], dtype=np.float32)
        pc_red = deepcopy(self.pc_tgt).apply_tran_degree(real_trans, angle)
        cc = self._calc_pc_cc(pc_red, resolution=self.res)
        local_info = None
        do_refine = self.local_refine if local_refine is None else bool(local_refine)
        if do_refine:
            pc_red, cc, local_info = self._local_refine_pc(pc_red, cc)
        return pc_red, cc, local_info

    def raw_candidate_records(self, items=None, limit=None):
        if items is None:
            items = self.refined_list if self.refined_list else self.result_list
        if items is None:
            return []
        if limit is None:
            limit = len(items)
        records = []
        for item in items[: max(0, int(limit))]:
            angle = np.asarray(item["angle"], dtype=np.float32)
            real_trans = np.asarray(item["real_trans"], dtype=np.float32)
            records.append(
                {
                    "pc": deepcopy(self.pc_tgt).apply_tran_degree(real_trans, angle),
                    "score": float(item.get("score", float("-inf"))),
                    "corr": float(item.get("score", float("-inf"))),
                    "angle": angle.tolist(),
                    "real_trans": real_trans.tolist(),
                    "vox_trans": tuple(int(v) for v in item["vox_trans"]) if "vox_trans" in item else None,
                    "raw_candidate": True,
                }
            )
        return records

    def _calc_pc_cc(self, pc, resolution=None):
        den_mol = pc.to_density(
            full_atom=True,
            resolution=self.res if resolution is None else resolution,
            voxel_size=self.eval_den.voxel_size,
            device=self.eval_den.device,
            datatype=self.eval_den.datatype,
        )
        cc = DensityInfo.get_cc(self.eval_den, den_mol)
        del den_mol
        try:
            cc = float(cc.detach().cpu().item())
        except AttributeError:
            cc = float(cc)
        if not np.isfinite(cc):
            return float("-inf")
        return cc

    @staticmethod
    def _pc_atom_coords(pc):
        coords = []
        for chain in pc.chain_iter():
            atom_array = chain.atom_array
            if atom_array is not None and len(atom_array) > 0:
                coords.append(atom_array.coord)
        if not coords:
            raise ValueError("No atoms available for local refinement")
        return np.concatenate(coords, axis=0).astype(np.float64)

    @classmethod
    def _pc_center(cls, pc):
        return cls._pc_atom_coords(pc).mean(axis=0)

    @staticmethod
    def _apply_local_delta(pc, pivot, delta_angle, delta_shift):
        rot_mtx = R.from_euler("xyz", delta_angle, degrees=True).as_matrix().astype(np.float32)
        pivot = np.asarray(pivot, dtype=np.float64)
        delta_shift = np.asarray(delta_shift, dtype=np.float64)
        # ProteinComplex uses row-vector coordinates: x' = x @ R.T + t.
        # This converts a center-pivoted local update into that global form.
        trans = delta_shift + pivot - pivot @ rot_mtx.T
        return deepcopy(pc).apply_tran_rot(trans.astype(np.float32), rot_mtx)

    @staticmethod
    def _apply_local_delta_coords(coords, pivot, delta_angle, delta_shift):
        rot_mtx = R.from_euler("xyz", delta_angle, degrees=True).as_matrix()
        pivot = np.asarray(pivot, dtype=np.float64)
        delta_shift = np.asarray(delta_shift, dtype=np.float64)
        return (coords - pivot) @ rot_mtx.T + pivot + delta_shift

    @staticmethod
    def _as_numpy_array(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    def _sampling_density_state(self):
        density = self._as_numpy_array(self.den_exp.density).astype(np.float32, copy=False)
        offset = self._as_numpy_array(self.den_exp.get_offset()).astype(np.float64, copy=False)
        apix = float(np.asarray(self.den_exp.apix).reshape(-1)[0])
        return density, offset, apix

    def _local_refine_pc_by_density_cc(self, pc_start, start_cc, rot_bound, shift_bound, maxiter):
        if maxiter <= 0:
            return pc_start, start_cc, None

        try:
            pivot = self._pc_center(pc_start)
            start_opt_cc = self._calc_pc_cc(pc_start, resolution=self.local_refine_res)
        except Exception:
            return pc_start, start_cc, None

        best_pc = pc_start
        best_score = start_opt_cc if np.isfinite(start_opt_cc) else float("-inf")
        best_params = np.zeros(6, dtype=np.float64)

        def evaluate(params):
            nonlocal best_pc, best_score, best_params
            params = np.asarray(params, dtype=np.float64)

            try:
                pc_trial = self._apply_local_delta(pc_start, pivot, params[:3], params[3:])
                cc = self._calc_pc_cc(pc_trial, resolution=self.local_refine_res)
            except Exception:
                return 1.0e6

            if np.isfinite(cc) and cc > best_score:
                best_score = cc
                best_pc = pc_trial
                best_params = params.copy()
            if not np.isfinite(cc):
                return 1.0e6
            return -cc

        bounds = [(-rot_bound, rot_bound)] * 3 + [(-shift_bound, shift_bound)] * 3

        try:
            result = minimize(
                evaluate,
                np.zeros(6, dtype=np.float64),
                method="Powell",
                bounds=bounds,
                options={
                    "maxiter": maxiter,
                    "xtol": 0.05,
                    "ftol": 1.0e-4,
                    "disp": False,
                },
            )
            evaluate(result.x)
        except Exception:
            return pc_start, start_cc, None

        final_cc = self._calc_pc_cc(best_pc, resolution=self.res)
        if not np.isfinite(final_cc) or final_cc < start_cc:
            return pc_start, start_cc, None

        return best_pc, final_cc, {
            "method": "density_cc",
            "start_corr": start_cc,
            "start_opt_corr": start_opt_cc,
            "optimized_opt_corr": best_score,
            "optimized_corr": final_cc,
            "opt_resolution": self.local_refine_res,
            "delta_angle": best_params[:3].tolist(),
            "delta_shift": best_params[3:].tolist(),
            "pivot": pivot.tolist(),
        }

    def _local_refine_pc_by_map_sampling(self, pc_start, start_cc):
        try:
            coords = self._pc_atom_coords(pc_start)
            pivot = coords.mean(axis=0)
            density, offset, apix = self._sampling_density_state()
        except Exception:
            return pc_start, start_cc, None

        sigma = float(os.environ.get("CRYONET_FIT_LOCAL_SAMPLE_SIGMA", "0"))
        sample_map = gaussian_filter(density, sigma=sigma) if sigma > 0 else density
        rot_bound = min(3.0, self.local_refine_rot)
        shift_bound = min(3.0, self.local_refine_shift)
        maxiter = max(20, min(self.local_refine_maxiter, 120))
        best_params = np.zeros(6, dtype=np.float64)
        best_score = float("-inf")

        def sample_score(params):
            trial_coords = self._apply_local_delta_coords(coords, pivot, params[:3], params[3:])
            grid_coords = (trial_coords - offset) / apix
            vals = map_coordinates(
                sample_map,
                [grid_coords[:, 0], grid_coords[:, 1], grid_coords[:, 2]],
                order=1,
                mode="constant",
                cval=0.0,
            )
            score = float(np.mean(vals))
            return score if np.isfinite(score) else float("-inf")

        def evaluate(params):
            nonlocal best_params, best_score
            params = np.asarray(params, dtype=np.float64)
            score = sample_score(params)
            if score > best_score:
                best_score = score
                best_params = params.copy()
            if not np.isfinite(score):
                return 1.0e6
            return -score

        bounds = [(-rot_bound, rot_bound)] * 3 + [(-shift_bound, shift_bound)] * 3

        try:
            result = minimize(
                evaluate,
                np.zeros(6, dtype=np.float64),
                method="Powell",
                bounds=bounds,
                options={
                    "maxiter": maxiter,
                    "xtol": 0.01,
                    "ftol": 1.0e-5,
                    "disp": False,
                },
            )
            evaluate(result.x)
            pc_best = self._apply_local_delta(pc_start, pivot, best_params[:3], best_params[3:])
            final_cc = self._calc_pc_cc(pc_best, resolution=self.res)
        except Exception:
            return pc_start, start_cc, None

        if not np.isfinite(final_cc) or final_cc < start_cc:
            return pc_start, start_cc, None

        return pc_best, final_cc, {
            "method": "map_sampling",
            "start_corr": start_cc,
            "optimized_corr": final_cc,
            "sample_score": best_score,
            "sample_sigma": sigma,
            "delta_angle": best_params[:3].tolist(),
            "delta_shift": best_params[3:].tolist(),
            "pivot": pivot.tolist(),
        }

    def _local_refine_pc(self, pc_start, start_cc):
        if not self.local_refine or self.local_refine_maxiter <= 0:
            return pc_start, start_cc, None

        best_pc, best_cc, density_info = self._local_refine_pc_by_density_cc(
            pc_start,
            start_cc,
            self.local_refine_rot,
            self.local_refine_shift,
            self.local_refine_maxiter,
        )
        stages = []
        if density_info is not None:
            stages.append(density_info)

        best_pc, best_cc, sample_info = self._local_refine_pc_by_map_sampling(best_pc, best_cc)
        sample_improved = sample_info is not None
        if sample_improved:
            stages.append(sample_info)
            best_pc, best_cc, polish_info = self._local_refine_pc_by_density_cc(
                best_pc,
                best_cc,
                min(3.0, self.local_refine_rot),
                min(3.0, self.local_refine_shift),
                max(20, self.local_refine_maxiter // 2),
            )
            if polish_info is not None:
                polish_info["method"] = "density_cc_polish"
                stages.append(polish_info)

        if not np.isfinite(best_cc) or best_cc < start_cc:
            return pc_start, start_cc, None

        local_info = {
            "start_corr": start_cc,
            "optimized_corr": best_cc,
            "opt_resolution": self.local_refine_res,
            "stages": stages,
        }
        if stages:
            last_stage = stages[-1]
            local_info["delta_angle"] = last_stage.get("delta_angle")
            local_info["delta_shift"] = last_stage.get("delta_shift")
            local_info["pivot"] = last_stage.get("pivot")
        return best_pc, best_cc, local_info

    def refine_top_results(self, top_n, *, bound=10.0, ang_interval=2.0, sort_by_ldp_recall=False):
        """Refine only the best coarse poses and keep the remaining coarse poses as fallback."""
        if top_n <= 0 or self.result_list is None:
            self.refined_list = []
            return
        top_n = min(int(top_n), len(self.result_list))
        if top_n == 0:
            self.refined_list = []
            return

        refined = []
        for result in self.result_list[:top_n]:
            x_list = np.arange(result["angle"][0] - bound, result["angle"][0] + bound + ang_interval, ang_interval)
            y_list = np.arange(result["angle"][1] - bound, result["angle"][1] + bound + ang_interval, ang_interval)
            z_list = np.arange(result["angle"][2] - bound, result["angle"][2] + bound + ang_interval, ang_interval)
            angle_list = np.array(np.meshgrid(x_list, y_list, z_list)).T.reshape(-1, 3).astype(np.float32)
            angle_list[angle_list < 0] += 360
            angle_list[angle_list > 360] -= 360

            if self.gpu:
                curr_result_list = self._search_angles_batched(angle_list)
            else:
                curr_result_list = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                    futures = {
                        executor.submit(self._rot_and_search_fft, rot_ang, False): rot_ang
                        for rot_ang in angle_list
                    }
                    for idx, future in enumerate(concurrent.futures.as_completed(futures)):
                        item = future.result()
                        item["id"] = idx
                        curr_result_list.append(item)
            if self.ldp_recall_mode:
                self._calc_ldp_recall(curr_result_list, progress_bar=False)
            if sort_by_ldp_recall and self.ldp_recall_mode:
                refined.append(max(curr_result_list, key=lambda x: x["ldp_recall"]))
            else:
                refined.append(max(curr_result_list, key=lambda x: x["score"]))

        if sort_by_ldp_recall and self.ldp_recall_mode:
            refined.sort(key=lambda x: x["ldp_recall"], reverse=True)
        else:
            refined.sort(key=lambda x: x["score"], reverse=True)
        self.refined_list = refined

    def prune_refine_candidates_for_raw_output(self):
        if self.result_list is None:
            return
        raw_refine_pool = self.raw_refine_pool_size
        if raw_refine_pool is None:
            raw_refine_pool = os.environ.get("CRYONET_BUILD_FIT_RAW_REFINE_POOL_SIZE")
        if raw_refine_pool in (None, ""):
            raw_refine_pool = os.environ.get("CRYONET_FIT_RAW_REFINE_POOL_SIZE")
        if raw_refine_pool in (None, ""):
            raw_refine_pool = os.environ.get("CRYONET_BUILD_FIT_REFINE_POOL_SIZE", "8")
        refine_limit = max(0, min(self.topn, int(raw_refine_pool)))
        if refine_limit > 0 and self.ang_interval >= 5:
            self.refine_top_results(refine_limit, sort_by_ldp_recall=self.ldp_recall_mode)
        else:
            self.refined_list = []
        ordered = list(self.refined_list or [])
        ordered.extend(self.result_list[refine_limit : self.topn])
        self.final_list = self.raw_candidate_records(ordered, self.topn)

    def _retrieve_data(self, result_list):
        for result in result_list:
            # sco_arr, overlap, cc, pcc, Nm, total, dot = get_score(
            #     self.ref_map, result["vec"], result["vox_trans"]
            # )
            
            # result["score_arr"] = sco_arr
            # result["overlap"] = overlap
            result["cc"] = cc
            result["pcc"] = pcc
            result["Nm"] = Nm
            result["total"] = total
            del result["vec"] 


    @staticmethod
    def _calc_ldp_recall_score_item(ldp_tree, ca_arr, rot_mtx, trans):
        """
        Calculate the recall score of LDP points given a rotation matrix and translation vector
        All arguments have to be torch tensors on GPU
        # ldp_arr: torch tensor of shape (N, 3)
        # ca_arr: torch tensor of shape (N, 3)
        # rot_mtx: torch tensor of shape (3, 3)
        # trans: torch tensor of shape (3, )
        """
        #
        # # rotated backbone CA
        # rot_backbone_ca = torch.matmul(ca_arr, rot_mtx) + trans
        rot_backbone_ca = np.dot(ca_arr, rot_mtx) + trans
        distances, indices = ldp_tree.query(rot_backbone_ca, k=1)
        coverage = np.sum(distances < 3.0) / len(rot_backbone_ca)
        return coverage


    def _calc_ldp_recall(self, results, sort=False, progress_bar=False):
        from scipy.spatial import KDTree
        ldp_atoms = self.ldp_atoms.cpu().numpy()
        ldp_tree = KDTree(ldp_atoms)
        bb_ca = self.backbone_ca.cpu().numpy()

        # if not progress_bar:
        iter_results = results  # calculate for each rotation
        # else:
            # iter_results = tqdm(results, desc="Calculating LDP Recall Score")
        for result in iter_results:
            r = R.from_euler("xyz", result["angle"], degrees=True)
            rot_mtx = (r.as_matrix()).T
            result["ldp_recall"] = self._calc_ldp_recall_score_item(
                ldp_tree, bb_ca, rot_mtx, result["real_trans"]
            )

        # sort by LDP recall
        if sort:
            results.sort(key=lambda x: x["ldp_recall"], reverse=True)

    def _remove_dup_results(self, topn=1):
        
        # if cfg.DEBUG:
            # print(f"###Start Duplicate Removal### {self.ang_interval}")
        no_dup_results, kept_index = deduplicate_v0(self.result_list[:topn*2], rot_tolerance_deg=10.0)
        # print(f"topn: {topn}")
        # no_dup_results, kept_index = deduplicate(self.result_list, self.pc_tgt, topn*10)
        self.result_list = no_dup_results


    @staticmethod
    def _print_result_stats(results, return_stats=False):
        score_arr = np.array([item["score"] for item in results])
        ave = np.mean(score_arr)
        std = np.std(score_arr)
        if return_stats:
            return ave, std

    def _print_result_item(self, item, i):
        line = f"{i} Corr: {item['corr']:.3f} "
        if 'score' in item:
            line += f" Score: {item['score']:.3f} "
        if 'cc' in item:
            line += f" CC: {item['cc']:.3f} "   
        # if "angle" in item:
        #     line += f" Angle: {item['angle']} "
        # if 'vox_trans' in item:
        #     line += f"Vox Trans: {item['vox_trans']} "
        # if 'real_trans' in item:
        #     line += f" Real Trans: {item['real_trans']} "
        if cfg.DEBUG:
            print(line)


        if self.ldp_recall_mode:
            if cfg.DEBUG:
                print("LDP Recall Score:", "{:.6f}".format(item["ldp_recall"]))

    def _convert_trans(self, rot_ang, vox_trans):

        r = R.from_euler("xyz", rot_ang, degrees=True)
        trans = np.array(vox_trans)

        if trans[0] > 0.5 * self.tgt_map.new_dim:
            trans[0] -= self.tgt_map.new_dim
        if trans[1] > 0.5 * self.tgt_map.new_dim:
            trans[1] -= self.tgt_map.new_dim
        if trans[2] > 0.5 * self.tgt_map.new_dim:
            trans[2] -= self.tgt_map.new_dim

        tgt_new_cent = r.apply(self.tgt_map.new_cent)  # rotate the center
        real_trans = self.ref_map.new_cent - (
                tgt_new_cent + trans * self.tgt_map.new_width)  # calculate new translation
        return real_trans

    def _rot_and_search_fft(self, rot_ang, return_data):
        if self.gpu:
            rot_mtx = R.from_euler("xyz", rot_ang, degrees=True).as_matrix().astype(np.float32)
            rot_mtx = torch.from_numpy(rot_mtx).to(self.device, non_blocking=True)
            # rot_mtx = euler_to_mtx(torch.tensor(np.radians(rot_ang), device=self.device, dtype=torch.float32))
            new_vec, new_data, _ = self._gpu_rot_map(
                self.tgt_map.new_data_gpu,
                self.tgt_map.vec_gpu,
                rot_mtx,
                self.tgt_map.search_pos_grid_gpu,
                self.device,
                rot_vec=True,
            )
        else:
            rot_mtx = R.from_euler("xyz", rot_ang, degrees=True).as_matrix().astype(np.float32)
            new_vec, new_data, _ = self._rot_map(
                self.tgt_map.new_data,
                self.tgt_map.vec,
                rot_mtx,
                self.search_pos_grid,
                rot_vec=True,
            )

        # V mode: vector-product scoring over x/y/z gradient channels.
        tgt_map_pre_fft_list = [new_vec[..., 0], new_vec[..., 1], new_vec[..., 2]]

        if self.gpu:
            fft_result_list = self._fft_get_prod_list(self.ref_map_fft_list_gpu, tgt_map_pre_fft_list)
        else:
            fft_result_list = self._fft_get_prod_list(self.ref_map_fft_list, tgt_map_pre_fft_list)

        # Search for best translation using FFT
        score, vox_trans = self._find_best_trans_by_fft_list(fft_result_list, gpu=self.gpu)
        result={}
        result['score'] = score / self.ref_map.new_data.size
        result['angle'] = rot_ang
        result['vox_trans'] = vox_trans
        # The Discovery scorer only consumes the pose and score. Keeping the
        # vector volume of every sampled rotation can exhaust host memory.
        if not self.gpu and (return_data or not self.discovery_scoring):
            result['vec'] = new_vec
        result['real_trans'] = self._convert_trans(result["angle"], result["vox_trans"])

        return result

    def _prepare_sparse_target(self):
        with torch.no_grad():
            nz_mask = self.tgt_map.new_data_gpu > 0
            self._tgt_nz_pos = torch.nonzero(nz_mask, as_tuple=False).to(self.device, dtype=torch.float32)
            self._tgt_nz_data = self.tgt_map.new_data_gpu[nz_mask]
            self._tgt_cent = torch.tensor(
                0.5 * float(self.tgt_map.new_data_gpu.shape[0]),
                device=self.device,
                dtype=torch.float32,
            )
            self._tgt_nz_vec = self.tgt_map.vec_gpu[nz_mask]

    def _effective_batch_size(self, requested_batch_size, concurrent_workers=1):
        batch_size = max(1, int(requested_batch_size))
        if not self.gpu:
            return batch_size

        try:
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
        except Exception:
            return batch_size

        per_rotation_bytes = self._estimate_rotation_batch_bytes()
        concurrent_workers = max(1, int(concurrent_workers))
        budget_fraction = float(os.environ.get("CRYONET_FIT_GPU_BATCH_FRACTION", "0.3"))
        budget_bytes = max(int(free_bytes * budget_fraction / concurrent_workers), per_rotation_bytes)
        tuned = max(1, budget_bytes // per_rotation_bytes)
        return max(1, min(batch_size, tuned))

    def _estimate_rotation_batch_bytes(self):
        dim = int(self.tgt_map.new_dim)
        dense_bytes = dim * dim * dim * 4
        sparse_bytes = int(self._tgt_nz_data.numel()) * 20
        return max(dense_bytes * 4 + sparse_bytes, 1)

    def _effective_batch_workers(self, requested_workers, batch_size):
        workers = max(1, int(requested_workers))
        if not self.gpu or workers == 1:
            return workers

        try:
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
        except Exception:
            return workers

        min_free_gb = float(os.environ.get("CRYONET_FIT_GPU_MIN_FREE_GB", "2"))
        min_free_bytes = int(min_free_gb * (1024 ** 3))
        per_worker_bytes = self._estimate_rotation_batch_bytes() * max(1, int(batch_size))
        usable_bytes = max(0, free_bytes - min_free_bytes)
        safe_workers = max(1, usable_bytes // max(per_worker_bytes, 1))
        return max(1, min(workers, int(safe_workers)))

    def _gpu_rot_map_batch(self, rot_matrices):
        with torch.no_grad():
            batch_size = rot_matrices.shape[0]
            dim = self.tgt_map.new_data_gpu.shape[0]
            rel_old_pos = self._tgt_nz_pos - self._tgt_cent
            new_pos = torch.matmul(rel_old_pos.unsqueeze(0), rot_matrices.transpose(1, 2))
            new_pos.add_(self._tgt_cent)
            new_pos.round_()

            in_bound_mask = torch.all((new_pos >= 0) & (new_pos < dim), dim=2)
            batch_indices = torch.arange(batch_size, device=self.device).unsqueeze(1).expand_as(in_bound_mask)

            valid_batch_indices = batch_indices[in_bound_mask]
            valid_new_pos = new_pos[in_bound_mask].long()
            valid_values = self._tgt_nz_data.unsqueeze(0).expand(batch_size, -1)[in_bound_mask]

            new_data_batch = torch.zeros(
                (batch_size, dim, dim, dim),
                device=self.device,
                dtype=torch.float32,
            )
            new_data_batch.index_put_(
                (
                    valid_batch_indices,
                    valid_new_pos[:, 0],
                    valid_new_pos[:, 1],
                    valid_new_pos[:, 2],
                ),
                valid_values,
                accumulate=True,
            )

            return new_data_batch

    def _gpu_rot_map(self, data, vec, mtx, new_pos_grid, device, rot_vec=True, ss_mix_score_mode=False, tgt_map_ss_data=None):
        if not ss_mix_score_mode and hasattr(self, "_tgt_nz_pos"):
            with torch.no_grad():
                dim = data.shape[0]
                rel_old_pos = self._tgt_nz_pos - self._tgt_cent
                new_pos = rel_old_pos @ mtx.T
                new_pos.add_(self._tgt_cent)
                new_pos.round_()

                in_bound_mask = torch.all((new_pos >= 0) & (new_pos < dim), axis=1)
                valid_new_pos = new_pos[in_bound_mask].long()

                new_data_array = torch.zeros_like(data, device=device, dtype=torch.float32, requires_grad=False)
                new_data_array[valid_new_pos[:, 0], valid_new_pos[:, 1], valid_new_pos[:, 2]] = self._tgt_nz_data[
                    in_bound_mask
                ]

                if rot_vec and self._tgt_nz_vec is not None:
                    valid_vec = self._tgt_nz_vec[in_bound_mask]
                    new_vec = valid_vec @ mtx.T
                    new_vec_array = torch.zeros_like(vec, device=device, dtype=torch.float32, requires_grad=False)
                    new_vec_array[valid_new_pos[:, 0], valid_new_pos[:, 1], valid_new_pos[:, 2]] = new_vec
                else:
                    new_vec_array = None

            return new_vec_array, new_data_array, None

        with torch.no_grad():
            # set the dimension to be x dimension as all dimension are the same
            dim = data.shape[0]

            # set the rotation center
            cent = 0.5 * float(dim)
            cent = torch.tensor(cent, device=device, dtype=torch.float32, requires_grad=False)

            # get relative new positions from center
            new_pos = new_pos_grid - cent

            # reversely rotate the new position lists to get old positions
            # old_pos = torch.einsum("ij, kj->ki", mtx.T, new_pos) + cent
            old_pos = new_pos @ mtx + cent

            # round old positions to nearest integer
            old_pos.round_()

            # init new vec and dens array
            new_data_array = torch.zeros_like(data, device=device, dtype=torch.float32, requires_grad=False)

            in_bound_mask = torch.all((old_pos >= 0) & (old_pos < dim), axis=1)

            # get valid old positions in bound
            valid_old_pos = (old_pos[in_bound_mask]).long()

            # get nonzero density positions in the map
            # non_zero_mask = data[valid_old_pos[:, 0], valid_old_pos[:, 1], valid_old_pos[:, 2]] > 0

            # apply nonzero mask to valid positions
            # non_zero_old_pos = valid_old_pos[non_zero_mask]

            # get corresponding new positions
            # new_pos = (new_pos[in_bound_mask][non_zero_mask] + cent).long()
            new_pos = new_pos[in_bound_mask].add_(cent).long()
            new_bound_mask = torch.all((new_pos >= 0) & (new_pos < dim), dim=1)
            new_pos = new_pos[new_bound_mask]
            valid_old_pos = valid_old_pos[new_bound_mask]

            # fill new density entries
            new_data_array[new_pos[:, 0], new_pos[:, 1], new_pos[:, 2]] = data[
                valid_old_pos[:, 0], valid_old_pos[:, 1], valid_old_pos[:, 2]
            ]

            if ss_mix_score_mode:
                new_ss_array = torch.zeros_like(tgt_map_ss_data, device=device, dtype=torch.float32,
                                                requires_grad=False)
                new_ss_array[new_pos[:, 0], new_pos[:, 1], new_pos[:, 2]] = tgt_map_ss_data[
                    valid_old_pos[:, 0], valid_old_pos[:, 1], valid_old_pos[:, 2]
                ]
            else:
                new_ss_array = None

            if rot_vec:
                new_vec_array = torch.zeros_like(vec, device=device, dtype=torch.float32, requires_grad=False)
                # fetch and rotate the vectors
                non_zero_vecs = vec[valid_old_pos[:, 0], valid_old_pos[:, 1], valid_old_pos[:, 2]]

                new_vec = non_zero_vecs @ mtx.T
                # new_vec = torch.einsum("ij, kj->ki", mtx, non_zero_vecs)

                # fill new vector entries
                new_vec_array[new_pos[:, 0], new_pos[:, 1], new_pos[:, 2]] = new_vec
            else:
                new_vec_array = None

        return new_vec_array, new_data_array, new_ss_array

    @staticmethod
    def _rot_map(data, vec, mtx, new_pos_grid, rot_vec=True, ss_mix_score_mode=False, tgt_map_ss_data=None):
        # set the dimension to be x dimension as all dimension are the same
        dim = data.shape[0]

        # set the rotation center
        cent = 0.5 * float(dim)

        # get relative new positions from center
        new_pos = new_pos_grid - cent

        # Pose export samples source voxels by the inverse rotation. For row
        # vectors Q = P @ R.T, the source positions are P = Q @ R. Keep the
        # established transform for ranking features and standalone fitting.
        pose = os.environ.get("CRYONET_FIT_DISCOVERY_POSE") == "1"
        old_pos = (new_pos @ (mtx if pose else mtx.T)) + cent
        old_pos = np.round(old_pos)  # round old positions to nearest integer (nearest voxel)

        # init new vec and dens array
        new_data_array = np.zeros_like(data)

        in_bound_mask = np.all((old_pos >= 0) & (old_pos < dim), axis=1)

        # get valid old positions in bound
        valid_old_pos = (old_pos[in_bound_mask]).astype(int)

        # get nonzero density positions in the map
        non_zero_mask = data[valid_old_pos[:, 0], valid_old_pos[:, 1], valid_old_pos[:, 2]] > 0

        # apply nonzero mask to valid positions
        non_zero_old_pos = valid_old_pos[non_zero_mask]

        # get corresponding new positions
        new_pos = (new_pos[in_bound_mask][non_zero_mask] + cent).astype(np.int32)
        new_bound_mask = np.all((new_pos >= 0) & (new_pos < dim), axis=1)
        new_pos = new_pos[new_bound_mask]
        non_zero_old_pos = non_zero_old_pos[new_bound_mask]

        # fill new density entries using fancy indexing
        new_data_array[new_pos[:, 0], new_pos[:, 1], new_pos[:, 2]] = data[
            non_zero_old_pos[:, 0], non_zero_old_pos[:, 1], non_zero_old_pos[:, 2]
        ]

        if rot_vec:
            new_vec_array = np.zeros_like(vec)
            # fetch and rotate the vectors
            non_zero_vecs = vec[non_zero_old_pos[:, 0], non_zero_old_pos[:, 1], non_zero_old_pos[:, 2]]

            # Use matrix multiplication directly instead of einsum for better performance
            new_vec = non_zero_vecs @ mtx.T

            # fill new vector entries
            new_vec_array[new_pos[:, 0], new_pos[:, 1], new_pos[:, 2]] = new_vec
        else:
            new_vec_array = None

        if ss_mix_score_mode:
            new_ss_array = np.zeros_like(tgt_map_ss_data)
            new_ss_array[new_pos[:, 0], new_pos[:, 1], new_pos[:, 2]] = tgt_map_ss_data[
                non_zero_old_pos[:, 0], non_zero_old_pos[:, 1], non_zero_old_pos[:, 2]
            ]
        else:
            new_ss_array = None

        return new_vec_array, new_data_array, new_ss_array

    def _fft_get_prod_list(self, ref_map_fft_list, tgt_map_fft_list):
        dot_product_list = []
        if self.gpu:

            for ref_fourier, tgt_real in zip(ref_map_fft_list, tgt_map_fft_list):
                tgt_fourier = torch.fft.rfftn(tgt_real)
                dot_fourier = ref_fourier * tgt_fourier
                dot_real = torch.fft.irfftn(dot_fourier, norm="forward")
                dot_product_list.append(dot_real)
        else:
            from pyfftw.interfaces import numpy_fft

            for ref_fourier, tgt_real in zip(ref_map_fft_list, tgt_map_fft_list):
                tgt_fourier = numpy_fft.rfftn(tgt_real)
                dot_fourier = ref_fourier * tgt_fourier
                dot_real = numpy_fft.irfftn(dot_fourier, norm="forward")
                dot_product_list.append(dot_real)

        return dot_product_list

    @staticmethod
    def _find_best_trans_by_fft_list(fft_result_list, gpu=False):
        if gpu:

            sum_arr = torch.zeros_like(fft_result_list[0])
            for item in fft_result_list:
                sum_arr += item
            best_score = torch.amax(sum_arr).cpu().numpy()
            trans = torch.argmax(sum_arr).cpu().numpy()
            trans = np.unravel_index(trans, sum_arr.shape)
            return best_score, trans
        else:
            sum_arr = np.sum(fft_result_list, axis=0)
            best_score = np.amax(sum_arr)
            trans = np.unravel_index(sum_arr.argmax(), sum_arr.shape)
            return best_score, trans

    @staticmethod
    def _find_best_trans_by_fft_list_ss(
            fft_result_list, alpha, vec_score_mean, vec_score_std, ss_score_mean, ss_score_std, gpu=False
    ):
        if gpu:
            sum_arr_v = torch.stack(fft_result_list[:3]).sum(dim=0)
            sum_arr_ss = torch.stack(fft_result_list[4:-1]).sum(dim=0)  # do not include nucleotide score

            # z-score normalization
            sum_arr_v = (sum_arr_v - vec_score_mean) / vec_score_std
            sum_arr_ss = (sum_arr_ss - ss_score_mean) / ss_score_std

            sum_arr_mixed = (1 - alpha) * sum_arr_v + alpha * sum_arr_ss
            best_score = torch.amax(sum_arr_mixed).cpu().numpy()
            best_trans = np.unravel_index(sum_arr_mixed.cpu().numpy().argmax(), sum_arr_mixed.shape)

        else:
            sum_arr_v = np.sum(fft_result_list[:3], axis=0)
            sum_arr_ss = np.sum(fft_result_list[3:-1], axis=0)  # do not include nucleotide score

            # z-score normalization
            sum_arr_v = (sum_arr_v - vec_score_mean) / vec_score_std
            sum_arr_ss = (sum_arr_ss - ss_score_mean) / ss_score_std

            sum_arr_mixed = (1 - alpha) * sum_arr_v + alpha * sum_arr_ss
            best_score = sum_arr_mixed.max()
            best_trans = np.unravel_index(sum_arr_mixed.argmax(), sum_arr_mixed.shape)

        return best_score, best_trans

    def _calc_angle_comb(self):
        """Calculate the all the possible combination of angles given the interval in degrees"""

        if self.confine_angles is not None:
            x_angle = y_angle = z_angle = np.arange(-self.confine_angles, self.confine_angles + 1, self.ang_interval)
        else:
            xy_limit = 360
            z_limit = 180

            x_angle = np.arange(0, xy_limit, self.ang_interval)
            y_angle = np.arange(0, xy_limit, self.ang_interval)
            z_angle = np.arange(0, z_limit + 1, self.ang_interval)

        # make sure positive angles are in the range of 0-360
        x_angle[x_angle < 0] += 360
        y_angle[y_angle < 0] += 360
        z_angle[z_angle < 0] += 180

        angle_comb = np.array(np.meshgrid(x_angle, y_angle, z_angle)).T.reshape(-1, 3)

        # compose angle_comb
        seen = set()
        for ang in angle_comb:
            r = R.from_euler("xyz", ang, degrees=True)
            quat = tuple(np.round(r.as_quat(), 4))
            if quat not in seen:
                seen.add(quat)
                self.angle_comb.append(ang)

    def do_batched(self, batch_size=8, max_workers=2):
        """
        Batched version of do() for better GPU utilization.
        Processes multiple rotations in parallel using GPU batch operations and threading.

        Args:
            batch_size: Number of rotations to process in each batch
            max_workers: Maximum number of concurrent batch workers (threads)
        """
        if not self.gpu:
            # print("Batched mode requires GPU. Falling back to regular mode.")
            return self.do()

        self.batch_size = self._effective_batch_size(batch_size, max_workers)
        self.batch_workers = max(1, max_workers)
        self.result_list = []
        # if cfg.DEBUG:
        #     print(f"###Start Batched Searching (batch_size={batch_size}, workers={max_workers})")

        # Convert all angle combinations to rotation matrices in bulk using scipy
        # This is much faster than calling R.from_euler for each angle
        angles_array = np.array(self.angle_comb, dtype=np.float32)
        rot_matrices = self._batch_euler_to_matrix(angles_array)  # Shape: (N, 3, 3)
        n_rotations = len(rot_matrices)

        # Calculate optimal number of batches and workers
        num_batches = (n_rotations + self.batch_size - 1) // self.batch_size
        num_workers = min(max_workers, num_batches, os.cpu_count() or 1)
        num_workers = self._effective_batch_workers(num_workers, self.batch_size)

        # if cfg.DEBUG:
        #     print(f"Processing {n_rotations} rotations in {num_batches} batches with {num_workers} workers")

        # Process batches using ThreadPoolExecutor for true parallelism
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            # Submit all batch tasks
            future_to_batch = {}
            for batch_idx in range(num_batches):
                batch_start = batch_idx * self.batch_size
                batch_end = min(batch_start + self.batch_size, n_rotations)
                future = executor.submit(
                    self._process_rotation_batch,
                    rot_matrices[batch_start:batch_end],
                    self.angle_comb[batch_start:batch_end],
                    batch_start
                )
                future_to_batch[future] = batch_idx

            # Collect results as they complete
            for future in concurrent.futures.as_completed(future_to_batch):
                batch_idx = future_to_batch[future]
                try:
                    batch_results = future.result()
                    self.result_list.extend(batch_results)
                    # if cfg.DEBUG:
                        # print(f"Completed batch {batch_idx + 1}/{num_batches}")
                except Exception as e:
                    print(f"Batch {batch_idx} failed with error: {e}")
                    import traceback
                    traceback.print_exc()

        del rot_matrices
        gc.collect()

        # Post-processing
        self.result_list.sort(key=lambda x: x["score"], reverse=True)

        # self.score_ave, self.score_std = self._print_result_stats(self.result_list, return_stats=True)
        # if cfg.DEBUG:
            # print("###Remove dup")
        if self.remove_dup:
            self._remove_dup_results(self.refine_pool_size)

        self._ensure_accurate_target_map()

        if self.ldp_recall_mode:
            self._calc_ldp_recall(self.result_list, sort=True)
        if self.raw_candidates:
            self.prune_refine_candidates_for_raw_output()
            self.cleanup()
            return
        if self.ang_interval >= 5:
            self.refine(2, self.refine_pool_size, sort_by_ldp_recall=self.ldp_recall_mode)

        if self.refined_list:
            self.final_list = self.refined_list[: self.topn]
        else:
            self.final_list = self.result_list[: self.topn]
        # if cfg.DEBUG:
        #     print("###_retrieve_data")
        # self._retrieve_data(self.final_list)
        # if cfg.DEBUG:
        #     print("###_save_topn_pdb")
        self._save_topn_pdb()
        self._print_result_stats(self.final_list)

        for i, item in enumerate(self.final_list):
            self._print_result_item(item, i)

        if cfg.DEBUG:
            corr_value = self.final_list[0]['corr'] if self.final_list and 'corr' in self.final_list[0] else 'N/A'
            end_time = time.time()
            duration = end_time - self.start_time
            if isinstance(corr_value, (int, float)):
                corr_repr = f"{corr_value:.3f}"
            else:
                corr_repr = str(corr_value)
            print(f"Completed process: corr: {corr_repr}, duration: {duration:.2f}s at {time.strftime('%H:%M:%S')}")

        self.cleanup()

    @staticmethod
    def _batch_euler_to_matrix(angles_deg):
        """
        Convert a batch of Euler angles (degrees) to rotation matrices using vectorized operations.

        Args:
            angles_deg: Array of shape (N, 3) with angles [alpha, beta, gamma] in degrees

        Returns:
            Rotation matrices of shape (N, 3, 3)
        """
        # Convert to radians
        angles_rad = np.radians(angles_deg)
        alpha, beta, gamma = angles_rad[:, 0], angles_rad[:, 1], angles_rad[:, 2]

        # Precompute trigonometric functions
        sin_a, cos_a = np.sin(alpha), np.cos(alpha)
        sin_b, cos_b = np.sin(beta), np.cos(beta)
        sin_c, cos_c = np.sin(gamma), np.cos(gamma)

        # Batch compute rotation matrices
        # Rz * Ry * Rx
        n = len(angles_deg)
        rot_matrices = np.zeros((n, 3, 3), dtype=np.float32)

        # Rz (rotation around Z axis)
        rot_matrices[:, 0, 0] = cos_c
        rot_matrices[:, 0, 1] = -sin_c
        rot_matrices[:, 1, 0] = sin_c
        rot_matrices[:, 1, 1] = cos_c
        rot_matrices[:, 2, 2] = 1.0

        # Ry (rotation around Y axis)
        Ry = np.zeros((n, 3, 3), dtype=np.float32)
        Ry[:, 0, 0] = cos_b
        Ry[:, 0, 2] = sin_b
        Ry[:, 1, 1] = 1.0
        Ry[:, 2, 0] = -sin_b
        Ry[:, 2, 2] = cos_b

        # Rx (rotation around X axis)
        Rx = np.zeros((n, 3, 3), dtype=np.float32)
        Rx[:, 1, 1] = cos_a
        Rx[:, 1, 2] = -sin_a
        Rx[:, 2, 1] = sin_a
        Rx[:, 2, 2] = cos_a
        Rx[:, 0, 0] = 1.0

        # Rz * Ry * Rx
        rot_matrices = rot_matrices @ Ry @ Rx

        return rot_matrices

    def _process_rotation_batch(self, rot_matrices, rot_angles, batch_start_idx=0):
        """
        Process a batch of rotations using GPU batch operations.
        Processes all rotations in the batch sequentially on GPU (since CUDA requires sequential execution),
        but batches are run in parallel across multiple threads.

        Args:
            rot_matrices: Array of rotation matrices shape (B, 3, 3)
            rot_angles: List of angles for this batch
            batch_start_idx: Starting index for logging
        """
        batch_results = []
        rot_matrices_torch = torch.from_numpy(rot_matrices).to(self.device, non_blocking=True)

        # Process each rotation in the batch (sequential on GPU, but batches are parallel across threads)
        for i in range(len(rot_matrices)):
            rot_mtx = rot_matrices_torch[i]
            rot_ang = rot_angles[i]

            new_vec, new_data, _ = self._gpu_rot_map(
                self.tgt_map.new_data_gpu,
                self.tgt_map.vec_gpu,
                rot_mtx,
                self.tgt_map.search_pos_grid_gpu,
                self.device,
                rot_vec=True,
            )

            # Prepare V-mode vector-product FFT channels.
            tgt_map_pre_fft_list = [new_vec[..., 0], new_vec[..., 1], new_vec[..., 2]]

            # FFT correlation
            fft_result_list = self._fft_get_prod_list(self.ref_map_fft_list_gpu, tgt_map_pre_fft_list)

            # Find best translation
            score, vox_trans = self._find_best_trans_by_fft_list(fft_result_list, gpu=True)

            result = {
                'score': score / self.ref_map.new_data.size,
                'angle': rot_ang,
                'vox_trans': vox_trans,
                'id': i + batch_start_idx, 
                'real_trans': self._convert_trans(rot_ang, vox_trans)
            }
            batch_results.append(result)

        return batch_results
