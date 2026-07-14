from pathlib import Path

import numpy as np
import torch

from cryonet.libs.density.density import DensityInfo
from cryonet.libs.density.mrc import MRCHeader
from cryonet.libs.structure.protein_complex import ProteinComplex


def _read_protein_complex(path):
    suffix = Path(str(path)).suffix.lower()
    if suffix == ".pdb":
        return ProteinComplex.from_pdb(path)
    if suffix in {".cif", ".mmcif"}:
        return ProteinComplex.from_cif(path, use_author_fields=True)
    raise ValueError(f"Unsupported structure file type: {path}")


def _sum_as_int(value):
    return int(value.item()) if hasattr(value, "item") else int(value)


def _voxel_offset(den):
    offset = den.get_offset()
    if not isinstance(offset, torch.Tensor):
        offset = torch.as_tensor(offset, device=den.device)
    else:
        offset = offset.to(den.device)

    apix = den.apix
    if isinstance(apix, torch.Tensor):
        apix = apix.to(den.device).reshape(-1)[0]
    else:
        apix = torch.as_tensor(apix, device=den.device).reshape(-1)[0]
    return torch.round(offset[:3] / apix).long()


def _erase_by_mask_keep_origin(tgt_den, msk_den):
    if tgt_den.datatype != "torch":
        tgt_den.to_torch()
    if msk_den.datatype != "torch":
        msk_den.to_torch()

    device = tgt_den.device
    tgt_off = _voxel_offset(tgt_den)
    msk_off = _voxel_offset(msk_den).to(device)
    t_whl = torch.tensor(tgt_den.shape, device=device, dtype=torch.long)
    m_whl = torch.tensor(msk_den.shape, device=device, dtype=torch.long)

    bmin = torch.maximum(tgt_off, msk_off)
    bmax = torch.minimum(tgt_off + t_whl, msk_off + m_whl)
    nwhl = bmax - bmin
    if torch.any(nwhl <= 0):
        return torch.empty(0, device=device)

    t_o = (bmin - tgt_off).tolist()
    m_o = (bmin - msk_off).tolist()
    t_e = (bmin - tgt_off + nwhl).tolist()
    m_e = (bmin - msk_off + nwhl).tolist()

    masked_density = tgt_den.density.clone()
    masked_density[t_o[0]:t_e[0], t_o[1]:t_e[1], t_o[2]:t_e[2]] = (
        masked_density[t_o[0]:t_e[0], t_o[1]:t_e[1], t_o[2]:t_e[2]]
        * msk_den.density[m_o[0]:m_e[0], m_o[1]:m_e[1], m_o[2]:m_e[2]].to(device)
    )
    return masked_density


def _density_to_mrc_storage(data, header):
    if isinstance(data, torch.Tensor):
        data = data.detach().cpu().numpy()
    data = np.asarray(data, dtype=np.float32)

    crs = header.get_crs()
    raw_t = data.transpose(np.argsort(crs))
    raw = raw_t.T

    expected_shape = (
        header.fields["nz"],
        header.fields["ny"],
        header.fields["nx"],
    )
    if raw.shape != expected_shape:
        raise ValueError(
            f"Output map shape {raw.shape} does not match input header shape "
            f"{expected_shape}"
        )
    return raw


def _save_density_like_input_map(data, input_map_path, output_map_path):
    header = MRCHeader.parse(input_map_path)
    raw = _density_to_mrc_storage(data, header)

    header.fields["mode"] = 2
    header.fields["amin"] = float(raw.min())
    header.fields["amax"] = float(raw.max())
    header.fields["amean"] = float(raw.mean())
    header.fields["rms"] = float(raw.std())

    with open(output_map_path, "wb") as fh:
        header.write(fh)
        fh.write(raw.tobytes())


def erase_map_with_pdb(pdbpath, mappath, outpath, resolution=3.0):
    print("erasing map with: ", pdbpath)
    denobj = DensityInfo(mappath)

    pc = _read_protein_complex(pdbpath)
    denobj_mol = pc.to_density(
        full_atom=True,
        resolution=resolution,
        voxel_size=denobj.apix,
    )
    mol_den = denobj_mol.density

    # Mask non-PDB region.
    mask = mol_den != 0
    if _sum_as_int(mask.sum()) == 0:
        print("warning!!! zero molecule density. ")
        return

    thr = (mol_den * mask).sum() / mask.sum()
    mask_one = mol_den < thr
    mask_zer = mol_den >= thr
    mol_den[mask_one] = 1.0
    mol_den[mask_zer] = 0.0

    denobj_mol_mask = DensityInfo(
        density=mol_den,
        offset=denobj_mol.offset,
        apix=denobj_mol.apix,
        datatype=denobj.datatype,
        device=denobj.device,
    )

    masked_density = _erase_by_mask_keep_origin(denobj, denobj_mol_mask)
    if masked_density.numel() == 0:
        print("warning!!! zero erasing. ")
    else:
        _save_density_like_input_map(masked_density, mappath, outpath)
        print("erased map: {}".format(outpath))
