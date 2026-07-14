from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from cryonet.libs.density.fitter import Fitter


class FastFitter(Fitter):
    def __init__(self, *args, fast_batch_size: int = 16, fast_batch_workers: int = 2, **kwargs):
        self.fast_batch_size = max(1, int(fast_batch_size))
        self.fast_batch_workers = max(1, int(fast_batch_workers))
        super().__init__(*args, **kwargs)
        if self.gpu:
            self._prepare_sparse_target()

    def _rot_and_search_fft(self, rot_ang, return_data):
        if not self.gpu:
            return super()._rot_and_search_fft(rot_ang, return_data)

        rot_mtx = self._angle_to_gpu_matrix(rot_ang)
        new_vec, new_data, _ = self._gpu_rot_map(
            self.tgt_map.new_data_gpu,
            self.tgt_map.vec_gpu,
            rot_mtx,
            self.tgt_map.search_pos_grid_gpu,
            self.device,
            rot_vec=True,
        )

        tgt_map_pre_fft_list = self._build_fft_inputs(new_vec, new_data)
        fft_result_list = self._fft_get_prod_list(self.ref_map_fft_list_gpu, tgt_map_pre_fft_list)
        score, vox_trans = self._find_best_trans_by_fft_list(fft_result_list, gpu=True)
        score = self._normalize_score(score)

        return {
            "score": score / self.ref_map.new_data.size,
            "angle": rot_ang,
            "vox_trans": vox_trans,
            "real_trans": self._convert_trans(rot_ang, vox_trans),
        }

    def refine(self, ang_interval, top_n, sort_by_ldp_recall=False, bound=10):
        if not self.gpu:
            return super().refine(ang_interval, top_n, sort_by_ldp_recall=sort_by_ldp_recall, bound=bound)

        self.refined_list = []
        top_n_list = self.result_list[:top_n]

        for result in top_n_list:
            x_list = np.arange(result["angle"][0] - bound, result["angle"][0] + bound + ang_interval, ang_interval)
            y_list = np.arange(result["angle"][1] - bound, result["angle"][1] + bound + ang_interval, ang_interval)
            z_list = np.arange(result["angle"][2] - bound, result["angle"][2] + bound + ang_interval, ang_interval)
            curr_refine_ang_list = np.array(np.meshgrid(x_list, y_list, z_list)).T.reshape(-1, 3).astype(np.float32)

            curr_refine_ang_list[curr_refine_ang_list < 0] += 360
            curr_refine_ang_list[curr_refine_ang_list > 360] -= 360

            curr_result_list = self._search_angles_batched(curr_refine_ang_list)
            if self.ldp_recall_mode:
                self._calc_ldp_recall(curr_result_list, sort=False)
            if sort_by_ldp_recall and self.ldp_recall_mode:
                self.refined_list.append(max(curr_result_list, key=lambda x: x["ldp_recall"]))
            else:
                self.refined_list.append(max(curr_result_list, key=lambda x: x["score"]))

        if sort_by_ldp_recall and self.ldp_recall_mode:
            self.refined_list.sort(key=lambda x: x["ldp_recall"], reverse=True)
        else:
            self.refined_list.sort(key=lambda x: x["score"], reverse=True)

    def _search_angles_batched(self, angle_list: np.ndarray) -> list[dict]:
        if len(angle_list) == 0:
            return []

        rot_matrices = self._batch_euler_to_matrix(np.asarray(angle_list, dtype=np.float32))
        n_rotations = len(rot_matrices)
        batch_size = max(1, min(self.fast_batch_size, n_rotations))
        num_batches = math.ceil(n_rotations / batch_size)
        cpu_count = os.cpu_count() or 1
        num_workers = max(1, min(self.fast_batch_workers, num_batches, cpu_count))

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
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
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

            for future in as_completed(future_to_batch):
                results.extend(future.result())

        return results

    def _process_rotation_batch(self, rot_matrices, rot_angles, batch_start_idx=0):
        if os.environ.get("CRYONET_FIT_TRUE_BATCH", "1") != "0":
            try:
                return self._process_rotation_batch_vectorized(rot_matrices, rot_angles, batch_start_idx)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                raise

        batch_results = []
        rot_matrices_torch = torch.from_numpy(rot_matrices).to(self.device, non_blocking=True)

        for i, rot_ang in enumerate(rot_angles):
            rot_mtx = rot_matrices_torch[i]
            new_vec, new_data, _ = self._gpu_rot_map(
                self.tgt_map.new_data_gpu,
                self.tgt_map.vec_gpu,
                rot_mtx,
                self.tgt_map.search_pos_grid_gpu,
                self.device,
                rot_vec=True,
            )

            tgt_map_pre_fft_list = self._build_fft_inputs(new_vec, new_data)
            fft_result_list = self._fft_get_prod_list(self.ref_map_fft_list_gpu, tgt_map_pre_fft_list)
            score, vox_trans = self._find_best_trans_by_fft_list(fft_result_list, gpu=True)
            score = self._normalize_score(score)

            batch_results.append(
                {
                    "score": score / self.ref_map.new_data.size,
                    "angle": rot_ang,
                    "vox_trans": vox_trans,
                    "id": i + batch_start_idx,
                    "real_trans": self._convert_trans(rot_ang, vox_trans),
                }
            )

        return batch_results

    def _process_rotation_batch_vectorized(self, rot_matrices, rot_angles, batch_start_idx=0):
        rot_matrices_torch = torch.from_numpy(rot_matrices).to(self.device, non_blocking=True)
        batch_size = int(rot_matrices_torch.shape[0])
        if batch_size == 0:
            return []

        with torch.no_grad():
            new_vec_batch = self._gpu_rot_vec_batch(rot_matrices_torch)
            sum_arr = None
            for channel_idx, ref_fourier in enumerate(self.ref_map_fft_list_gpu):
                tgt_fourier = torch.fft.rfftn(new_vec_batch[..., channel_idx], dim=(-3, -2, -1))
                dot_fourier = ref_fourier.unsqueeze(0) * tgt_fourier
                dot_real = torch.fft.irfftn(
                    dot_fourier,
                    s=new_vec_batch.shape[1:4],
                    dim=(-3, -2, -1),
                    norm="forward",
                )
                sum_arr = dot_real if sum_arr is None else sum_arr.add_(dot_real)
                del tgt_fourier, dot_fourier, dot_real
            del new_vec_batch

            if sum_arr is None:
                return []

            scores, vox_transes = self._find_best_trans_batch(sum_arr)
            scores = self._normalize_score(scores)
            scores = (scores / self.ref_map.new_data.size).detach().cpu().numpy()
            vox_transes = vox_transes.detach().cpu().numpy()
            del sum_arr

        batch_results = []
        for i, rot_ang in enumerate(rot_angles):
            vox_trans = tuple(int(v) for v in vox_transes[i])
            batch_results.append(
                {
                    "score": float(scores[i]),
                    "angle": rot_ang,
                    "vox_trans": vox_trans,
                    "id": i + batch_start_idx,
                    "real_trans": self._convert_trans(rot_ang, vox_trans),
                }
            )
        return batch_results

    def _gpu_rot_vec_batch(self, rot_matrices):
        batch_size = rot_matrices.shape[0]
        dim = int(self.tgt_map.vec_gpu.shape[0])
        valid_batch_indices, valid_new_pos, in_bound_mask = self._batched_rotated_positions(rot_matrices, dim)
        rotated_vec = torch.matmul(self._tgt_nz_vec.unsqueeze(0), rot_matrices.transpose(1, 2))
        valid_vec = rotated_vec[in_bound_mask]
        new_vec_batch = torch.zeros((batch_size, dim, dim, dim, 3), device=self.device, dtype=torch.float32)
        new_vec_batch.index_put_(
            (valid_batch_indices, valid_new_pos[:, 0], valid_new_pos[:, 1], valid_new_pos[:, 2]),
            valid_vec,
            accumulate=False,
        )
        return new_vec_batch

    def _batched_rotated_positions(self, rot_matrices, dim):
        rel_old_pos = self._tgt_nz_pos - self._tgt_cent
        new_pos = torch.matmul(rel_old_pos.unsqueeze(0), rot_matrices.transpose(1, 2))
        new_pos.add_(self._tgt_cent)
        new_pos.round_()
        in_bound_mask = torch.all((new_pos >= 0) & (new_pos < dim), dim=2)
        batch_indices = torch.arange(rot_matrices.shape[0], device=self.device).unsqueeze(1).expand_as(in_bound_mask)
        valid_batch_indices = batch_indices[in_bound_mask]
        valid_new_pos = new_pos[in_bound_mask].long()
        return valid_batch_indices, valid_new_pos, in_bound_mask

    def _find_best_trans_batch(self, sum_arr):
        flat = sum_arr.reshape(sum_arr.shape[0], -1)
        scores, indices = torch.max(flat, dim=1)
        dim_y = sum_arr.shape[2]
        dim_z = sum_arr.shape[3]
        x = indices // (dim_y * dim_z)
        y = (indices // dim_z) % dim_y
        z = indices % dim_z
        return scores, torch.stack((x, y, z), dim=1)

    def _angle_to_gpu_matrix(self, rot_ang):
        rot_mtx = R.from_euler("xyz", rot_ang, degrees=True).as_matrix().astype(np.float32)
        return torch.from_numpy(rot_mtx).to(self.device, non_blocking=True)

    def _build_fft_inputs(self, new_vec, new_data):
        return [new_vec[..., 0], new_vec[..., 1], new_vec[..., 2]]

    def _normalize_score(self, score):
        return score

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

    def _gpu_rot_map(
        self,
        data,
        vec,
        mtx,
        new_pos_grid,
        device,
        rot_vec=True,
        ss_mix_score_mode=False,
        tgt_map_ss_data=None,
    ):
        if ss_mix_score_mode or not hasattr(self, "_tgt_nz_pos"):
            return super()._gpu_rot_map(
                data,
                vec,
                mtx,
                new_pos_grid,
                device,
                rot_vec=rot_vec,
                ss_mix_score_mode=ss_mix_score_mode,
                tgt_map_ss_data=tgt_map_ss_data,
            )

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
