"""Legacy FFT scoring mode helpers kept for reference.

Runtime fitting is V-only now. This file preserves the previous multimode
pre-FFT scoring transforms so old O/C/P/L behavior can be inspected without
keeping mode switches in the hot path.
"""

from __future__ import annotations

from enum import Enum

import numpy as np
import torch
from scipy.ndimage import laplace


class LegacyMode(Enum):
    V = "VecProduct"
    O = "Overlap"
    C = "CC"
    P = "PCC"
    L = "Laplacian"


def normalize_legacy_mode(mode: str) -> str:
    if mode in LegacyMode.__members__:
        return LegacyMode[mode].value
    return mode


def build_legacy_ref_fft_inputs(ref_map, mode: str):
    mode = normalize_legacy_mode(mode)
    ref_x_real = ref_map.vec[:, :, :, 0]
    if mode == "Overlap":
        ref_x_real = np.where(ref_map.new_data > 0, 1.0, 0.0)
    elif mode == "CC":
        ref_x_real = np.where(ref_map.new_data > 0, ref_map.new_data, 0.0)
    elif mode == "PCC":
        ref_x_real = np.where(ref_map.new_data > 0, ref_map.new_data - ref_map.ave, 0.0)
    elif mode == "Laplacian":
        ref_x_real = laplace(ref_map.new_data, mode="constant", cval=0.0)

    ref_x_fourier = np.conj(np.fft.rfftn(ref_x_real))
    if mode != "VecProduct":
        return [ref_x_fourier]

    ref_y_fourier = np.conj(np.fft.rfftn(ref_map.vec[:, :, :, 1]))
    ref_z_fourier = np.conj(np.fft.rfftn(ref_map.vec[:, :, :, 2]))
    return [ref_x_fourier, ref_y_fourier, ref_z_fourier]


def build_legacy_target_fft_inputs_cpu(new_vec, new_data, tgt_map, mode: str):
    mode = normalize_legacy_mode(mode)
    if mode == "VecProduct":
        return [new_vec[..., 0], new_vec[..., 1], new_vec[..., 2]]

    x2 = new_data
    if mode == "Overlap":
        x2 = np.where(x2 > 0, 1.0, 0.0)
    elif mode == "CC":
        x2 = np.where(x2 > 0, x2, 0.0)
    elif mode == "PCC":
        x2 = np.where(x2 > 0, x2 - tgt_map.ave, 0.0)
    elif mode == "Laplacian":
        x2 = laplace(x2, mode="constant", cval=0.0)
    return [x2]


def build_legacy_target_fft_inputs_gpu(
    new_vec,
    new_data,
    tgt_map,
    mode: str,
    zero_tensor,
    one_tensor,
    device,
):
    mode = normalize_legacy_mode(mode)
    if mode == "VecProduct":
        return [new_vec[..., 0], new_vec[..., 1], new_vec[..., 2]]

    x2 = new_data
    if mode == "Overlap":
        x2 = torch.where(x2 > zero_tensor, one_tensor, zero_tensor)
    elif mode == "CC":
        x2 = torch.where(x2 > zero_tensor, x2, zero_tensor)
    elif mode == "PCC":
        x2 = torch.where(x2 > zero_tensor, x2 - tgt_map.ave, zero_tensor)
    elif mode == "Laplacian":
        x2 = torch.from_numpy(laplace(x2.cpu().numpy(), mode="constant", cval=0.0)).to(
            device, non_blocking=True
        )
    return [x2]


def build_legacy_target_fft_batch_gpu(new_data_batch, tgt_map, mode: str, zero_tensor, one_tensor, device):
    mode = normalize_legacy_mode(mode)
    if mode == "Overlap":
        return torch.where(new_data_batch > zero_tensor, one_tensor, zero_tensor)
    if mode == "CC":
        return torch.where(new_data_batch > zero_tensor, new_data_batch, zero_tensor)
    if mode == "PCC":
        return torch.where(new_data_batch > zero_tensor, new_data_batch - tgt_map.ave, zero_tensor)
    if mode == "Laplacian":
        return torch.from_numpy(laplace(new_data_batch.cpu().numpy(), mode="constant", cval=0.0)).to(
            device, non_blocking=True
        )
    return new_data_batch


def normalize_legacy_score(score, ref_map, mode: str):
    mode = normalize_legacy_mode(mode)
    if mode == "CC":
        return score / (ref_map.std ** 2)
    if mode == "PCC":
        return score / (ref_map.std_norm_ave ** 2)
    return score
