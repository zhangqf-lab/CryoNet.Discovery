# Copyright (c) CryoNet Team, and its affiliates. All Rights Reserved
# Copyright (c) Kui Xu, Tsinghua Univ. All Rights Reserved
# 
import os,math
import numpy as np
from copy import deepcopy
from scipy import ndimage as nd
import time
from numba import jit, prange
import torch
import warnings
from skimage.filters import threshold_otsu

warnings.filterwarnings("ignore", category=RuntimeWarning, 
                        message="Unrecognised machine stamp: 0x00 0x00 0x00 0x00")
warnings.filterwarnings("ignore", category=RuntimeWarning, 
                        module="mrcfile")


def threshold_otsu_auto(image):
    if isinstance(image, torch.Tensor):
        image = image.detach()
        if image.is_cuda:
            image = image.cpu()
        image = image.numpy()
    return threshold_otsu(image)

def xcorr(x, y, normed=True, detrend=False, maxlags=None):
    # Cross correlation of two signals of equal length
    # Returns the coefficients when normed=True
    # Returns inner products when normed=False
    # Usage: lags, c = xcorr(x,y,maxlags=len(x)-1)
    # Optional detrending e.g. mlab.detrend_mean

    Nx = len(x)
    if Nx != len(y):
        raise ValueError('x and y must be equal length')
    
    # if detrend:
    #     import matplotlib.mlab as mlab
    #     x = mlab.detrend_mean(np.asarray(x)) # can set your preferences here
    #     y = mlab.detrend_mean(np.asarray(y))
    
    c = np.correlate(x, y)

    if normed:
        n = np.sqrt(np.dot(x, x) * np.dot(y, y)) # this is the transformation function
        c = np.true_divide(c,n)

    # if maxlags is None:
    #     maxlags = Nx - 1

    # if maxlags >= Nx or maxlags < 1:
    #     raise ValueError('maglags must be None or strictly '
    #                      'positive < %d' % Nx)/home/huangfuyao/proj/cryonet.fit/cryonet/libs/density/density.py

    # lags = np.arange(-maxlags, maxlags + 1)
    # c = c[Nx - 1 - maxlags:Nx + maxlags]
    # return lags, c
    return c[0]
@jit(nopython=True)
def calc(stp, endp, pos, data, fsiv):
    """Mean shift algorithm using Gaussian filter to sample data in original MRC density map"""
    dtotal = 0.0
    pos2 = np.zeros((3,))
    pos_x, pos_y, pos_z = pos[0], pos[1], pos[2]

    for xp in range(stp[0], endp[0]):
        rx = float(xp) - pos_x
        rx2 = rx * rx
        for yp in range(stp[1], endp[1]):
            ry = float(yp) - pos_y
            ry2 = ry * ry
            ry2_plus_rx2 = ry2 + rx2
            for zp in range(stp[2], endp[2]):
                rz = float(zp) - pos_z
                rz2 = rz * rz
                d2 = ry2_plus_rx2 + rz2
                v = data[xp][yp][zp] * np.exp(-1.5 * d2 * fsiv)
                dtotal += v
                pos2[0] += v * xp
                pos2[1] += v * yp
                pos2[2] += v * zp

    return dtotal, pos2
@jit(nopython=True)
def do_resample_and_vec( 
    src_xwidth,
    src_orig,
    src_dims,
    src_data,
    dest_xwidth,
    dest_orig,
    new_dim,
    dreso,
    ss_data,
):
    """
    The do_resample_and_vec function takes in the following parameters:
        src_xwidth - The width of the source map.
        src_orig - The origin of the source map.
        src_dims - The dimensions of the source map.
        src_data - A array contains the density data. The shape of the array is (xdim, ydim, zdim).
    :param src_xwidth: Calculate the grid step
    :param src_orig: Define the origin of the source volume
    :param src_dims: Determine the size of the source volume
    :param src_data: Data of the source volume
    :param dest_xwidth: Determine the size of the new grid
    :param dest_orig: Define the origin of the destination volume
    :param new_dim: Determine the size of the new volume
    :param dreso: Determine the Guassian filter size
    :param ss_data: data of the secondary structure
    :param : Determine the resolution of the new map
    :return: The density map, the unit vectors and the secondary structure data
    """

    gstep = src_xwidth
    fs = (dreso / gstep) * 0.5
    fs = fs**2
    fsiv = 1.0 / fs
    fmaxd = (dreso / gstep) * 2.0
    # print(f"fmaxd: {fmaxd} fsiv: {fsiv}")
    # print("#fsiv=", fsiv)

    dest_vec = np.zeros((new_dim, new_dim, new_dim, 3), dtype="float32")
    dest_data = np.zeros((new_dim, new_dim, new_dim), dtype="float32")
    dest_ss_data = np.zeros((new_dim, new_dim, new_dim, 4), dtype="float32")

    for x in range(new_dim):
        for y in range(new_dim):
            for z in range(new_dim):

                xyz_arr = np.array((x, y, z))
                pos = (xyz_arr * dest_xwidth + dest_orig - src_orig) / src_xwidth

                # check density

                if (
                    pos[0] < 0
                    or pos[1] < 0
                    or pos[2] < 0
                    or pos[0] >= src_dims[0]
                    or pos[1] >= src_dims[1]
                    or pos[2] >= src_dims[2]
                ):
                    continue

                if src_data[int(pos[0])][int(pos[1])][int(pos[2])] == 0:
                    continue

                # Start Point
                stp = (pos - fmaxd).astype(np.int32)

                # set start and end point
                if stp[0] < 0:
                    stp[0] = 0
                if stp[1] < 0:
                    stp[1] = 0
                if stp[2] < 0:
                    stp[2] = 0

                # End Point
                endp = (pos + fmaxd + 1).astype(np.int32)

                if endp[0] >= src_dims[0]:
                    endp[0] = src_dims[0]
                if endp[1] >= src_dims[1]:
                    endp[1] = src_dims[1]
                if endp[2] >= src_dims[2]:
                    endp[2] = src_dims[2]

                # compute the total density
                dtotal, pos2 = calc(stp, endp, pos, src_data, fsiv)

                if ss_data is not None:
                    dest_ss_data[x][y][z][0], _ = calc(stp, endp, pos, ss_data[..., 0], fsiv)
                    dest_ss_data[x][y][z][1], _ = calc(stp, endp, pos, ss_data[..., 1], fsiv)
                    dest_ss_data[x][y][z][2], _ = calc(stp, endp, pos, ss_data[..., 2], fsiv)
                    dest_ss_data[x][y][z][3], _ = calc(stp, endp, pos, ss_data[..., 3], fsiv)

                if np.isclose(dtotal, 0.0):  # check for infinitesimal density due to numerical error
                    continue

                dest_data[x][y][z] = dtotal

                rd = 1.0 / dtotal

                pos2 *= rd

                tmpcd = pos2 - pos

                dvec = np.sqrt(tmpcd[0] ** 2 + tmpcd[1] ** 2 + tmpcd[2] ** 2)

                if dvec == 0:
                    dvec = 1.0

                rdvec = 1.0 / dvec

                dest_vec[x][y][z] = tmpcd * rdvec

    return dest_data, dest_vec, dest_ss_data


def do_resample_and_vec_fast(
    src_xwidth,
    src_orig,
    src_dims,
    src_data,
    dest_xwidth,
    dest_orig,
    new_dim,
    dreso,
    ss_data,
):
    """
    Vectorized NumPy version using 3D Gaussian convolution for maximum speed.
    This version uses scipy.ndimage for highly optimized convolutions.

    The function takes in the following parameters:
        src_xwidth - The width of the source map.
        src_orig - The origin of the source map.
        src_dims - The dimensions of the source map.
        src_data - A array contains the density data. The shape of the array is (xdim, ydim, zdim).
    :param src_xwidth: Calculate the grid step
    :param src_orig: Define the origin of the source volume
    :param src_dims: Determine the size of the source volume
    :param src_data: Data of the source volume
    :param dest_xwidth: Determine the size of the new grid
    :param dest_orig: Define the origin of the destination volume
    :param new_dim: Determine the size of the new volume
    :param dreso: Determine the Guassian filter size
    :param ss_data: data of the secondary structure
    :return: The density map, the unit vectors and the secondary structure data
    """
    from scipy.ndimage import gaussian_filter

    gstep = src_xwidth
    sigma = dreso / (np.pi * gstep)  # Gaussian sigma

    # Convert to float32 for better performance
    src_data = src_data.astype(np.float32)

    # Create coordinate grids for the destination
    dest_coords = np.mgrid[0:new_dim, 0:new_dim, 0:new_dim].astype(np.float32)

    # Map destination coordinates to source coordinate space
    src_x = (dest_coords[0] * dest_xwidth + dest_orig[0] - src_orig[0]) / src_xwidth
    src_y = (dest_coords[1] * dest_xwidth + dest_orig[1] - src_orig[1]) / src_xwidth
    src_z = (dest_coords[2] * dest_xwidth + dest_orig[2] - src_orig[2]) / src_xwidth

    # Create mask for valid coordinates
    valid_mask = (
        (src_x >= 0) & (src_x < src_dims[0]) &
        (src_y >= 0) & (src_y < src_dims[1]) &
        (src_z >= 0) & (src_z < src_dims[2])
    )

    # Initialize output arrays
    dest_data = np.zeros((new_dim, new_dim, new_dim), dtype=np.float32)
    dest_vec = np.zeros((new_dim, new_dim, new_dim, 3), dtype=np.float32)
    dest_ss_data = np.zeros((new_dim, new_dim, new_dim, 4), dtype=np.float32) if ss_data is not None else None

    # Apply Gaussian smoothing to source data
    smoothed_data = gaussian_filter(src_data, sigma=sigma, mode='constant', cval=0.0)

    # Interpolate smoothed data to destination grid using trilinear interpolation
    # Round coordinates for nearest neighbor (can be replaced with trilinear for more accuracy)
    src_x_int = np.round(src_x).astype(np.int32)
    src_y_int = np.round(src_y).astype(np.int32)
    src_z_int = np.round(src_z).astype(np.int32)

    # Extract data at valid positions
    valid_x = src_x_int[valid_mask]
    valid_y = src_y_int[valid_mask]
    valid_z = src_z_int[valid_mask]

    # Fill destination data
    dest_data[valid_mask] = smoothed_data[valid_x, valid_y, valid_z]

    # Calculate gradients for vector field using central differences
    grad_y, grad_x, grad_z = np.gradient(smoothed_data)

    # Interpolate gradients to destination grid
    dest_vec[..., 0][valid_mask] = grad_x[valid_x, valid_y, valid_z]
    dest_vec[..., 1][valid_mask] = grad_y[valid_x, valid_y, valid_z]
    dest_vec[..., 2][valid_mask] = grad_z[valid_x, valid_y, valid_z]

    # Normalize vectors
    vec_norm = np.linalg.norm(dest_vec, axis=3, keepdims=True)
    vec_norm[vec_norm == 0] = 1.0  # Avoid division by zero
    dest_vec = dest_vec / vec_norm

    # Handle secondary structure data
    if ss_data is not None:
        ss_data = ss_data.astype(np.float32)
        for c in range(4):
            ss_smoothed = gaussian_filter(ss_data[..., c], sigma=sigma, mode='constant', cval=0.0)
            dest_ss_data[..., c][valid_mask] = ss_smoothed[valid_x, valid_y, valid_z]

    return dest_data, dest_vec, dest_ss_data


@jit(nopython=True, parallel=True)
def do_resample_and_vec_para(
    src_xwidth,
    src_orig,
    src_dims,
    src_data,
    dest_xwidth,
    dest_orig,
    new_dim,
    dreso,
):
    """
    Parallelized version of do_resample_and_vec using Numba's prange for acceleration.
    
    The function takes in the following parameters:
        src_xwidth - The width of the source map.
        src_orig - The origin of the source map.
        src_dims - The dimensions of the source map.
        src_data - A array contains the density data. The shape of the array is (xdim, ydim, zdim).
    :param src_xwidth: Calculate the grid step
    :param src_orig: Define the origin of the source volume
    :param src_dims: Determine the size of the source volume
    :param src_data: Data of the source volume
    :param dest_xwidth: Determine the size of the new grid
    :param dest_orig: Define the origin of the destination volume
    :param new_dim: Determine the size of the new volume
    :param dreso: Determine the Guassian filter size
    :param ss_data: data of the secondary structure
    :return: The density map, the unit vectors and the secondary structure data
    """

    gstep = src_xwidth
    fs = (dreso / gstep) * 0.5
    fs = fs * fs
    fsiv = 1.0 / fs
    fmaxd = (dreso / gstep) * 2.0

    dest_vec = np.zeros((new_dim, new_dim, new_dim, 3), dtype=np.float32)
    dest_data = np.zeros((new_dim, new_dim, new_dim), dtype=np.float32)

    # Pre-calculate coordinate arrays for the destination grid
    for x in prange(new_dim):
        for y in range(new_dim):
            for z in range(new_dim):
                xyz_arr = np.array((x, y, z), dtype=np.float32)
                pos = (xyz_arr * dest_xwidth + dest_orig - src_orig) / src_xwidth

                # check bounds
                if (
                    pos[0] < 0
                    or pos[1] < 0
                    or pos[2] < 0
                    or pos[0] >= src_dims[0]
                    or pos[1] >= src_dims[1]
                    or pos[2] >= src_dims[2]
                ):
                    continue

                # Quick check: if the center position has zero density, skip
                ix, iy, iz = int(pos[0]), int(pos[1]), int(pos[2])
                if src_data[ix][iy][iz] == 0:
                    continue

                # Start Point
                stp = (pos - fmaxd).astype(np.int32)

                # set start and end point
                if stp[0] < 0:
                    stp[0] = 0
                if stp[1] < 0:
                    stp[1] = 0
                if stp[2] < 0:
                    stp[2] = 0

                # End Point
                endp = (pos + fmaxd + 1.0).astype(np.int32)

                if endp[0] >= src_dims[0]:
                    endp[0] = src_dims[0]
                if endp[1] >= src_dims[1]:
                    endp[1] = src_dims[1]
                if endp[2] >= src_dims[2]:
                    endp[2] = src_dims[2]

                # compute the total density using vectorized calc
                dtotal, pos2 = calc(stp, endp, pos, src_data, fsiv)

               

                if np.isclose(dtotal, 0.0):
                    continue

                dest_data[x][y][z] = dtotal

                rd = 1.0 / dtotal
                pos2 = pos2 * rd

                tmpcd = pos2 - pos
                dvec = np.sqrt(tmpcd[0] * tmpcd[0] + tmpcd[1] * tmpcd[1] + tmpcd[2] * tmpcd[2])

                if dvec == 0:
                    dvec = 1.0

                rdvec = 1.0 / dvec
                dest_vec[x][y][z] = tmpcd * rdvec

    return dest_data, dest_vec



def unify_dims(map_list, voxel_size):
    """
    The unify_dims function takes a list of EM maps and a voxel size as input.
    It then finds the maximum dimension among all the maps in the list, and sets
    the new_dim attribute of each map to this value. It also adjusts each map's
    new_orig attribute so that it is centered on its original center point.

    :param map_list: Pass in the list of maps to be unified
    :param voxel_size: Calculate the new origin of the map
    :return: A list of maps with the same dimensions
    """
    dims = np.array([em_map.new_dim for em_map in map_list])
    max_dim = np.max(dims)
    for em_map in map_list:
        em_map.new_dim = max_dim
        em_map.new_orig = em_map.new_cent - 0.5 * voxel_size * max_dim
def mol_atom_density_np(atom_coords, atom_weight, res=3.0, voxel_size=1.0):

    """
    numpy version mol density by coords

    args:
        atom_coords: (N,3)
    """
    if isinstance(atom_coords, torch.Tensor):
        atom_coords = atom_coords.numpy()
    if isinstance(atom_weight, float):
        atom_weight = np.zeros(atom_coords.shape[0]) + atom_weight
    
    bmin = np.floor(atom_coords.min(axis=0)) 
    bmax = np.ceil(atom_coords.max(axis=0))  

    # transform coords into density space
    coords_den = atom_coords / voxel_size
    bcen = (bmax + bmin) / 2 / voxel_size
    
    # mol density
    step_size = 50
    grid_edg  = math.sqrt(-math.log(1e-7))
    gauss_radius = res / math.pi / voxel_size
    gbox = int(grid_edg * gauss_radius)
    grid_size = (gbox+1) * step_size
    gauss_grid = np.exp(-(np.arange(grid_size) / (gauss_radius * step_size))**2)
    # The Discovery ranking model was calibrated with an unextended lookup
    # table. An out-of-grid candidate has a missing score in this mode.
    strict_grid = os.environ.get("CRYONET_FIT_DISCOVERY") == "1"

    def grid_index(delta):
        index = int(np.fabs(delta) * step_size)
        if strict_grid and index >= grid_size:
            raise ValueError("Gaussian density lookup outside the reference grid")
        return min(index, grid_size - 1)

    def mol_atom(x, y, z):

        ii,jj,kk = [],[],[]
        for k in range(-gbox, gbox):
            ind = grid_index(k - z)
            kk.append(gauss_grid[ind])
        for j in range(-gbox, gbox):
            ind = grid_index(j - y)
            jj.append(gauss_grid[ind])
        for i in range(-gbox, gbox):
            ind = grid_index(i - x)
            ii.append(gauss_grid[ind])
        ade = np.einsum('i,j,k',ii,jj,kk)
        return ade

    boxsize = np.ceil((bmax - bmin) / voxel_size + 2 * gbox).astype(int)
    box0 = (bcen - boxsize / 2).astype(int)
    box1 = (bcen + boxsize / 2).astype(int)
    density = np.zeros((boxsize[0] , boxsize[1] , boxsize[2]))

    for s in range(0, coords_den.shape[0]):
        c = coords_den[s]
        aw = atom_weight[s]
        p0 = (c - gbox).astype(int) - box0
        p1 = (c + gbox).astype(int) - box0
        c  = np.round(c,8)
        atom_cube = aw * mol_atom(c[0]-int(c[0]), c[1]-int(c[1]) ,c[2]-int(c[2]))
        w,h,l = atom_cube.shape
        density[p0[0]:p0[0]+w, p0[1]:p0[1]+h, p0[2]:p0[2]+l] += atom_cube
    offset = box0 * voxel_size
    return density, offset

def mol_atom_density_th_low(atom_coords, atom_weight, res=3.0, voxel_size=1.0):
    """
    troch version mol density by coords

    args:
        atom_coords: (N,3)
    """
    if isinstance(atom_coords, np.ndarray):
        atom_coords = torch.froom_numpy(atom_coords)
    if isinstance(atom_weight, float):
        atom_weight = torch.zeros(atom_coords.shape[0]) + atom_weight

    device = atom_coords.device
    bmin = torch.floor(atom_coords.amin(dim=0))
    bmax = torch.ceil(atom_coords.amax(dim=0))
    coords_den = atom_coords / voxel_size
    
    bcen = (bmax + bmin) / 2 / voxel_size
    
    # mol density
    step_size = 50
    grid_edg  = math.sqrt(-math.log(1e-7))
    gauss_radius = res / math.pi / voxel_size
    gbox = int(grid_edg * gauss_radius)
    grid_size = (gbox+1) * step_size
    gsphere = int(4 * gauss_radius)
    def mol_atom(x, y, z):
        ra = torch.arange(-gsphere, gsphere, device=device).float()
        ii = torch.exp(-torch.pow(ra - x.repeat(len(ra)), 2))
        jj = torch.exp(-torch.pow(ra - y.repeat(len(ra)), 2))
        kk = torch.exp(-torch.pow(ra - z.repeat(len(ra)), 2))
        ade = torch.einsum('i,j,k',ii,jj,kk)
        return ade

    boxsize = torch.ceil((bmax - bmin) / voxel_size + 2 * gsphere).int() 
    box0 = torch.floor(bcen - (boxsize.float() / 2.0)).int()
    box1 = torch.floor(bcen + (boxsize.float() / 2.0)).int()
    density = torch.zeros((boxsize[0].item(), boxsize[1].item(), boxsize[2].item()), device=device)
    
    for s in range(0, coords_den.shape[0]):
        c = coords_den[s]
        aw = atom_weight[s]
        
        p0 = (c - gsphere).int() - box0
        atom_cube = aw * mol_atom(c[0]-int(c[0]), c[1]-int(c[1]) ,c[2]-int(c[2]))
        w,h,l = atom_cube.shape
        d_sz = density[p0[0]:p0[0]+w, p0[1]:p0[1]+h, p0[2]:p0[2]+l].shape
        density[p0[0]:p0[0]+w, p0[1]:p0[1]+h, p0[2]:p0[2]+l] += atom_cube[:d_sz[0],:d_sz[1],:d_sz[2]]
        # except:
        #     print(atom_cube.shape)
        #     print(p0[0],p0[0]+w, p0[1],p0[1]+h, p0[2],p0[2]+l)
        #     import pdb;pdb.set_trace()
    offset = box0 * voxel_size
    return density, offset

def mol_atom_density_th_v1(atom_coords, atom_weight, res=3.0, voxel_size=1.0): # 计算耗时：1.3543s
    """
    torch version mol density by coords

    args:
        atom_coords: (N,3)
    """
    print(atom_coords.shape, voxel_size, res)
    voxel_size = 2.0
    if isinstance(atom_coords, np.ndarray):
        atom_coords = torch.from_numpy(atom_coords)
    if isinstance(atom_weight, float):
        atom_weight = torch.zeros(atom_coords.shape[0]) + atom_weight
    elif isinstance(atom_weight, list):
        atom_weight = torch.from_numpy(np.array(atom_weight))

    device = atom_coords.device
    atom_weight = atom_weight.to(device)
    bmin = torch.floor(atom_coords.amin(dim=0))
    bmax = torch.ceil(atom_coords.amax(dim=0))
    coords_den = atom_coords / voxel_size
    
    bcen = (bmax + bmin) / 2 / voxel_size
    
    # mol density
    step_size = 50
    grid_edg  = math.sqrt(-math.log(1e-7))
    gauss_radius = res / math.pi / voxel_size
    gbox = int(grid_edg * gauss_radius)
    grid_size = (gbox+1) * step_size
    gsphere = int(4 * gauss_radius)
    
    # Compute boxsize and initialize density tensor
    boxsize = torch.ceil((bmax - bmin) / voxel_size + 2 * gsphere + 1 ).int()
    box0 = torch.floor(bcen - (boxsize.float() / 2.0)).int()
    box1 = torch.floor(bcen + (boxsize.float() / 2.0)).int()
    density = torch.zeros((boxsize[0].item(), boxsize[1].item(), boxsize[2].item()), device=device)
    
    # Vectorized computation for all atoms
    N = coords_den.shape[0]
    L = 2 * gsphere  # Number of grid points per axis in the Gaussian cube
    
    # Calculate fractional offsets for each atom's position
    x_offsets = coords_den[:, 0] - coords_den[:, 0].int().float()
    y_offsets = coords_den[:, 1] - coords_den[:, 1].int().float()
    z_offsets = coords_den[:, 2] - coords_den[:, 2].int().float()
    
    # Generate Gaussian distributions for each axis
    ra = torch.arange(-gsphere, gsphere, device=device).float()  # (L,)
    ra_expanded = ra.unsqueeze(0).expand(N, -1)  # (N, L)
    
    ii = torch.exp(-torch.pow(ra_expanded - x_offsets.unsqueeze(1), 2))  # (N, L)
    jj = torch.exp(-torch.pow(ra_expanded - y_offsets.unsqueeze(1), 2))  # (N, L)
    kk = torch.exp(-torch.pow(ra_expanded - z_offsets.unsqueeze(1), 2))  # (N, L)
    
    # Compute 3D Gaussian cubes for all atoms
    atom_cubes = torch.einsum('ni,nj,nk->nijk', ii, jj, kk)  # (N, L, L, L)
    atom_cubes *= atom_weight.view(-1, 1, 1, 1)  # Apply atom weights
    
    # Calculate global coordinates for each cube's grid points
    p0_all = (coords_den - gsphere).int() - box0  # (N, 3)
    offsets = torch.stack(torch.meshgrid(
        torch.arange(L, device=device),
        torch.arange(L, device=device),
        torch.arange(L, device=device),
    indexing='ij')).to(device)  # (3, L, L, L)
    
    # Expand dimensions for broadcasting
    p0_all_expanded = p0_all.view(N, 3, 1, 1, 1)  # (N, 3, 1, 1, 1)
    offsets_expanded = offsets.unsqueeze(0)  # (1, 3, L, L, L)
    global_coords = p0_all_expanded + offsets_expanded  # (N, 3, L, L, L)
    
    # Create validity mask for coordinates
    boxsize_tensor = torch.tensor([boxsize[0], boxsize[1], boxsize[2]], device=device)
    valid_x = (global_coords[:, 0] >= 0) & (global_coords[:, 0] < boxsize_tensor[0])
    valid_y = (global_coords[:, 1] >= 0) & (global_coords[:, 1] < boxsize_tensor[1])
    valid_z = (global_coords[:, 2] >= 0) & (global_coords[:, 2] < boxsize_tensor[2])
    valid_mask = valid_x & valid_y & valid_z  # (N, L, L, L)
    # Apply mask to atom cubes
    atom_cubes *= valid_mask.float()  # Zero out invalid positions
    
    # Flatten indices and values for scatter addition
    x_indices = global_coords[:, 0, ...].reshape(-1).long()
    y_indices = global_coords[:, 1, ...].reshape(-1).long()
    z_indices = global_coords[:, 2, ...].reshape(-1).long()
    values = atom_cubes.reshape(-1)
    
    # Accumulate values into density tensor
    density.index_put_((x_indices, y_indices, z_indices), values, accumulate=True)
    offset = box0 * voxel_size
    return density, offset

def mol_atom_density_th_v3(atom_coords, atom_weight, res=3.0, voxel_size=1.0): # 计算耗时：1.3543s
    """
    torch version mol density by coords

    args:
        atom_coords: (N,3)
    """
    # voxel_size = 2.
    # res = 4.0

    # print(atom_coords.shape, voxel_size, res)
    # atom_weight = 14.0
    if isinstance(atom_coords, np.ndarray):
        atom_coords = torch.from_numpy(atom_coords)
    if isinstance(atom_weight, float):
        atom_weight = torch.zeros(atom_coords.shape[0]) + atom_weight
    elif isinstance(atom_weight, list):
        atom_weight = torch.from_numpy(np.array(atom_weight))

    device = atom_coords.device
    atom_weight = atom_weight.to(device)
    bmin = torch.floor(atom_coords.amin(dim=0))
    bmax = torch.ceil(atom_coords.amax(dim=0))
    coords_den = atom_coords / voxel_size
    
    bcen = (bmax + bmin) / 2 / voxel_size
    
    # mol density
    step_size = 50
    grid_edg  = math.sqrt(-math.log(1e-7))
    gauss_radius = res / math.pi / voxel_size
    gbox = int(grid_edg * gauss_radius)
    grid_size = (gbox+1) * step_size
    gsphere = int(4 * gauss_radius)
    
    # Compute boxsize and initialize density tensor
    # boxsize = torch.ceil((bmax - bmin) / voxel_size + 2 * gsphere).int()
    # 调整为增加1的余量
    boxsize = torch.ceil((bmax - bmin) / voxel_size + 2 * gsphere + 1).int()    
    box0 = torch.floor(bcen - (boxsize.float() / 2.0)).int()
    box1 = torch.floor(bcen + (boxsize.float() / 2.0)).int()
    density = torch.zeros((boxsize[0].item(), boxsize[1].item(), boxsize[2].item()), device=device)
    
    # Vectorized computation for all atoms
    N = coords_den.shape[0]
    L = 2 * gsphere  # Number of grid points per axis in the Gaussian cube
    
    # Calculate fractional offsets for each atom's position
    x_offsets = coords_den[:, 0] - coords_den[:, 0].int().float()
    y_offsets = coords_den[:, 1] - coords_den[:, 1].int().float()
    z_offsets = coords_den[:, 2] - coords_den[:, 2].int().float()
    
    # Generate Gaussian distributions for each axis
    ra = torch.arange(-gsphere, gsphere, device=device).float()  # (L,)
    ra_expanded = ra.unsqueeze(0).expand(N, -1)  # (N, L)
    
    ii = torch.exp(-torch.pow(ra_expanded - x_offsets.unsqueeze(1), 2))  # (N, L)
    jj = torch.exp(-torch.pow(ra_expanded - y_offsets.unsqueeze(1), 2))  # (N, L)
    kk = torch.exp(-torch.pow(ra_expanded - z_offsets.unsqueeze(1), 2))  # (N, L)
    
    # Compute 3D Gaussian cubes for all atoms
    atom_cubes = torch.einsum('ni,nj,nk->nijk', ii, jj, kk)  # (N, L, L, L)
    atom_cubes *= atom_weight.view(-1, 1, 1, 1)  # Apply atom weights
    
    # Calculate global coordinates for each cube's grid points
    p0_all = (coords_den - gsphere).int() - box0  # (N, 3)
    offsets = torch.stack(torch.meshgrid(
        torch.arange(L, device=device),
        torch.arange(L, device=device),
        torch.arange(L, device=device),
    indexing='ij')).to(device)  # (3, L, L, L)
    
    # Expand dimensions for broadcasting
    p0_all_expanded = p0_all.view(N, 3, 1, 1, 1)  # (N, 3, 1, 1, 1)
    offsets_expanded = offsets.unsqueeze(0)  # (1, 3, L, L, L)
    global_coords = p0_all_expanded + offsets_expanded  # (N, 3, L, L, L)
    
    # Create validity mask for coordinates
    boxsize_tensor = torch.tensor([boxsize[0], boxsize[1], boxsize[2]], device=device)
    valid_x = (global_coords[:, 0] >= 0) & (global_coords[:, 0] < boxsize_tensor[0].float() - 1e-6)
    valid_y = (global_coords[:, 1] >= 0) & (global_coords[:, 1] < boxsize_tensor[1].float() - 1e-6)
    valid_z = (global_coords[:, 2] >= 0) & (global_coords[:, 2] < boxsize_tensor[2].float() - 1e-6)

    valid_mask = valid_x & valid_y & valid_z  # (N, L, L, L)
    # Apply mask to atom cubes
    atom_cubes *= valid_mask.float()  # Zero out invalid positions
    
    # Flatten only valid coordinates before scatter; invalid indices can equal boxsize at boundaries.
    valid_flat = valid_mask.reshape(-1)
    x_indices = global_coords[:, 0, ...].reshape(-1).long()[valid_flat]
    y_indices = global_coords[:, 1, ...].reshape(-1).long()[valid_flat]
    z_indices = global_coords[:, 2, ...].reshape(-1).long()[valid_flat]
    values = atom_cubes.reshape(-1)[valid_flat]
    if values.numel() > 0:
        density.index_put_((x_indices, y_indices, z_indices), values, accumulate=True)
    offset = box0 * voxel_size

    return density, offset

def mol_atom_density_th(atom_coords, atom_weight, res=3.0, voxel_size=1.0): # 计算耗时：1.3543s
    """
    torch version mol density by coords

    args:
        atom_coords: (N,3)
    """
    # voxel_size = 2.
    # res = 4.0

    # print(atom_coords.shape, voxel_size, res)
    # atom_weight = 14.0
    if isinstance(atom_coords, np.ndarray):
        atom_coords = torch.from_numpy(atom_coords)
    if isinstance(atom_weight, float):
        atom_weight = torch.zeros(atom_coords.shape[0]) + atom_weight
    elif isinstance(atom_weight, list):
        atom_weight = torch.from_numpy(np.array(atom_weight))

    device = atom_coords.device
    atom_weight = atom_weight.to(device)
    bmin = torch.floor(atom_coords.amin(dim=0))
    bmax = torch.ceil(atom_coords.amax(dim=0))
    coords_den = atom_coords / voxel_size
    
    bcen = (bmax + bmin) / 2 / voxel_size
    
    # mol density
    step_size = 50
    grid_edg  = math.sqrt(-math.log(1e-7))
    gauss_radius = res / math.pi / voxel_size
    gbox = int(grid_edg * gauss_radius)
    grid_size = (gbox+1) * step_size
    gsphere = int(4 * gauss_radius)
    
    # Compute boxsize and initialize density tensor
    # boxsize = torch.ceil((bmax - bmin) / voxel_size + 2 * gsphere).int()
    # 调整为增加1的余量
    # boxsize = torch.ceil((bmax - bmin) / voxel_size + 2 * gsphere + 1).int()    
    boxsize = torch.ceil((bmax - bmin) / voxel_size + 2 * gsphere +1 ).int()    
    box0 = torch.floor(bcen - (boxsize.float() / 2.0)).int()
    box1 = torch.floor(bcen + (boxsize.float() / 2.0)).int()
    density = torch.zeros((boxsize[0].item(), boxsize[1].item(), boxsize[2].item()), device=device)
    
    # Vectorized computation for all atoms
    N = coords_den.shape[0]
    L = 2 * gsphere  # Number of grid points per axis in the Gaussian cube
    
    # Calculate fractional offsets for each atom's position
    rounded_coords_den = torch.round(coords_den)
    x_offsets = coords_den[:, 0] - rounded_coords_den[:, 0].float()
    y_offsets = coords_den[:, 1] - rounded_coords_den[:, 1].float()
    z_offsets = coords_den[:, 2] - rounded_coords_den[:, 2].float()


    
    # Generate Gaussian distributions for each axis
    ra = torch.arange(-gsphere, gsphere, device=device).float()  # (L,)
    ra_expanded = ra.unsqueeze(0).expand(N, -1)  # (N, L)
    
    ii = torch.exp(-torch.pow(ra_expanded - x_offsets.unsqueeze(1), 2))  # (N, L)
    jj = torch.exp(-torch.pow(ra_expanded - y_offsets.unsqueeze(1), 2))  # (N, L)
    kk = torch.exp(-torch.pow(ra_expanded - z_offsets.unsqueeze(1), 2))  # (N, L)
    
    # Compute 3D Gaussian cubes for all atoms
    atom_cubes = torch.einsum('ni,nj,nk->nijk', ii, jj, kk)  # (N, L, L, L)
    atom_cubes *= atom_weight.view(-1, 1, 1, 1)  # Apply atom weights
    
    # Calculate global coordinates for each cube's grid points
    # p0_all = (coords_den - gsphere).int() - box0  # (N, 3)
    p0_all = (rounded_coords_den - gsphere).int() - box0
    offsets = torch.stack(torch.meshgrid(
        torch.arange(L, device=device),
        torch.arange(L, device=device),
        torch.arange(L, device=device),
    indexing='ij')).to(device)  # (3, L, L, L)
    
    # Expand dimensions for broadcasting
    p0_all_expanded = p0_all.view(N, 3, 1, 1, 1)  # (N, 3, 1, 1, 1)
    offsets_expanded = offsets.unsqueeze(0)  # (1, 3, L, L, L)
    global_coords = p0_all_expanded + offsets_expanded  # (N, 3, L, L, L)
    
    # Create validity mask for coordinates
    boxsize_tensor = torch.tensor([boxsize[0], boxsize[1], boxsize[2]], device=device)
    valid_x = (global_coords[:, 0] >= 0) & (global_coords[:, 0] < boxsize_tensor[0].float() - 1e-6)
    valid_y = (global_coords[:, 1] >= 0) & (global_coords[:, 1] < boxsize_tensor[1].float() - 1e-6)
    valid_z = (global_coords[:, 2] >= 0) & (global_coords[:, 2] < boxsize_tensor[2].float() - 1e-6)

    valid_mask = valid_x & valid_y & valid_z  # (N, L, L, L)
    # Apply mask to atom cubes
    atom_cubes *= valid_mask.float()  # Zero out invalid positions
    
    # Flatten only valid coordinates before scatter; invalid indices can equal boxsize at boundaries.
    valid_flat = valid_mask.reshape(-1)
    x_indices = global_coords[:, 0, ...].reshape(-1).long()[valid_flat]
    y_indices = global_coords[:, 1, ...].reshape(-1).long()[valid_flat]
    z_indices = global_coords[:, 2, ...].reshape(-1).long()[valid_flat]
    values = atom_cubes.reshape(-1)[valid_flat]
    if torch.isnan(values).any() or torch.isinf(values).any():
        print("数据中包含 NaN 或 Inf")

    if values.numel() > 0:
        density.index_put_((x_indices, y_indices, z_indices), values, accumulate=True)
    offset = box0 * voxel_size

    return density, offset

def mol_atom_density(atom_coords, atom_weight, res=3.0, voxel_size=1.0, datatype="numpy"):
    if datatype=="numpy":
        return mol_atom_density_np(atom_coords, atom_weight, res, voxel_size)
    elif datatype=="torch":
        return mol_atom_density_th(atom_coords, atom_weight, res, voxel_size)
    else:
        raise "wrong datatype: "+datatype

class DensityInfo:
    def __init__(self, mrc_path=None, density=None, offset=(0.0, 0.0, 0.0), apix=1.0, ispg=1, ss_data=None, thr=None, parser="mrc",
                datatype="torch", device=torch.device("cpu"), stats=True, verbose=0):
        self.device = device
        self.datatype = datatype
        self.path = mrc_path
        self.parser = parser
        self.verbose = verbose
        if mrc_path is None:
            self.set_density(density)
            self.set_offset(offset)
            self.set_apix(apix)
            self.set_ispg(ispg)
        else:
            den_info = self.__get_map_data__(mrc_path)
            self.set_density(den_info['density'])
            self.set_offset(den_info['offset']) # voxel 单位的偏移量
            self.set_apix(den_info['apix'])
            self.set_ispg(den_info['ispg'])
        self.thr = thr
        self.get_thr()
        self.set_stats()
        self.ss_data = ss_data
        if self.ss_data is not None:
            self.ss_data = np.swapaxes(self.ss_data, 0, 2)  # order is coil, beta, alpha, nucleotides

        # 获取密度数据的形状和类型
        if isinstance(self.density, torch.Tensor):
            shape = self.density.shape
            is_torch = True
        else:
            shape = np.array(self.density.shape)
            is_torch = False
        
        # ========== 基础属性（EMmap 兼容） ==========
        # 维度（从 shape 推导）
        self.xdim = int(shape[0])
        self.ydim = int(shape[1])
        self.zdim = int(shape[2])
        # set the center to be the half the dimensions
        self.cent = np.array(
            [
                self.xdim * 0.5,
                self.ydim * 0.5,
                self.zdim * 0.5,
            ]
        )
        # 体素大小（假设各向同性，使用 apix）
        self.xwidth = self.apix
        self.ywidth = self.apix
        self.zwidth = self.apix
        self.set_resample_info()


    def __get_map_data__(self, mrc_path):
        
        if mrc_path.endswith(".npz"):
            if os.path.exists(mrc_path):
                return self.__get_map_data_from_npz__(mrc_path)
            else:
                mrc_path = mrc_path.replace(".npz",".mrc")
        assert os.path.exists(mrc_path), mrc_path+" not found!"

        
        # parse map file
        if self.parser=="mrc":
            return self.__get_map_data_by_mrc__(mrc_path)
        
        import mrcfile
        try:
            mapfile = mrcfile.open(mrc_path)
        except Exception as e:
            raise (mrc_path, " ERROR!!!!", e)

        dsize = mapfile.data.shape
        if len(dsize) != 3:
            print(mrc_path, "size error:", len(dsize))
            return
        x = int(mapfile.header["nxstart"])
        y = int(mapfile.header["nystart"])
        z = int(mapfile.header["nzstart"])
        c = mapfile.header.mapc - 1
        r = mapfile.header.mapr - 1
        s = mapfile.header.maps - 1
        crs = [c, r, s]
        x0, y0, z0 = list(mapfile.header["origin"].tolist())
        apix = mapfile.voxel_size.x

        offset = [x*apix + x0, y*apix + y0, z*apix + z0]

        offset = (offset[crs[0]], offset[crs[1]], offset[crs[2]])
        
        cella = np.array(mapfile.header["cella"].tolist())
        

        m_data = mapfile.data.T.transpose(crs[0],crs[1],crs[2])
        return {'density': m_data, 'offset': offset, 'apix': apix, 'ispg': 1}

    def __get_map_data_from_npz__(self, npz_path):
        if self.verbose>0:
            print("reading map file from: ", npz_path)
        blob = np.load(npz_path, allow_pickle=True)
        # if 'data' in blob.keys():
        #     density_key = 'data'
        # else:
        density_key = 'density'
        # if 'im_info' in blob.keys():
        #     info     = blob['im_info']
        # elif 'densityinfo' in blob.keys():
        info     = blob['densityinfo']
        # else:
        #     info     = blob['info']
        apix = info[3]
        offset = info[6:9]
        # return {'density': blob[density_key].squeeze(), 'offset': offset, 'apix': apix, 'ispg': 1}
        return {'density': blob[density_key], 'offset': offset, 'apix': apix, 'ispg': 1}

    def __get_map_data_by_mrc__(self, mrc_path):
        from .mrc import MRC
        mapfile = MRC(mrc_path)
        return {'density': mapfile.data, 'offset': mapfile.offset, 'apix': mapfile.apix, 'ispg': 1}

    def set_density(self, density):
        if self.datatype == "numpy":
            self.density = density
        else:
            if isinstance(density, torch.Tensor):
                self.density = density
            elif isinstance(density, np.ndarray):
                self.density = torch.from_numpy(density).to(self.device)
                # self.density = torch.from_numpy(deepcopy(density)).to(self.device)
            else:
                raise "error data type of density {}".format(type(density))
    
    def get_density(self):
        return self.density

    def to(self, device):
        return DensityInfo(density=self.density.to(device), offset=self.offset.to(device), apix=self.apix, device=device)

    def to_torch(self):
        self.datatype = "torch"
        self.density = torch.from_numpy(self.density).to(self.device)
        self.set_offset(self.offset)

    def to_numpy(self):
        self.datatype = "numpy"
        self.density = self.density.numpy()
        self.offset = self.offset.numpy()

    def to_dict(self):
        return dict(
            density=self.density,
            densityinfo=self.get_info(),
            apix=self.apix,
            offset=self.offset)

    def cpu(self):
        self.device = torch.device("cpu")
        den_cpu = self.to(self.device)
        return den_cpu

    def __repr__(self):
        """Print Density object as ."""
        s = self.size
        info = "<DensityInfo ({},{},{}) > \n".format(s[0].item(), s[1].item(), s[2].item(), ) \
             + "offset:  \t({:.4f},{:.4f},{:.4f})\n".format(self.offset[0], self.offset[1], self.offset[2]) \
             + "apix:    \t{:.4f}\n".format(self.apix) \
             + "min:     \t{:.4f}\n".format(self.min) \
             + "max:     \t{:.4f}\n".format(self.max) \
             + "mean:    \t{:.4f}\n".format(self.mean) \
             + "mean1s:  \t{:.4f}\n".format(self.mean1s) \
             + "meanp:   \t{:.4f}\n".format(self.meanp) \
             + "meanp1s: \t{:.4f}\n".format(self.meanp1s) 
        return info

    def set_stats(self):
        self.mean  = self.density.mean()
        self.meanp = self.density[self.density>self.mean].mean()
        
        self.std   = self.density.std()
        self.stdp  = self.density[self.density>self.mean].std()

        self.mean1s = self.mean + self.std
        self.meanp1s = self.meanp + self.stdp

        self.min   = self.density.min()
        self.max   = self.density.max()

        self.size = torch.tensor(self.density.shape, device=self.device)

        if type(self.density) == np.ndarray:
            self.numel = np.size(self.density)
        else:
            self.numel = self.density.numel()

        self.shape   = self.density.shape
        # self.size    = self.density.shape
    def set_resample_info(self):
        # initialize the vector array to be same shape as data but will all zeros
        self.vec = np.zeros((self.xdim, self.ydim, self.zdim, 3), dtype="float32")

        # initialize all the statistics values
        self.dsum = None  # total density value
        self.Nact = None  # non-zero density voxel count
        self.ave = None  # average density value
        self.std_norm_ave = None  # L2 norm normalized with average density value
        self.std_norm = None  # denormalize L2 norm

        # resampled map parameter and fitter related
        self.new_dim = None
        self.new_width = None
        self.new_cent = None
        self.new_orig = None
        self.new_data = None

    def get_thr(self):
        if self.thr is None:
            self.thr = threshold_otsu_auto(self.density)
        
    def meanns(self, n=1):
        return self.mean + n*self.std

    def meanpns(self, n=1):
        return self.meanp + n*self.stdp

    # def get_size(self):
    #     return 
    def get_linkage_matrix0(self, sb=None, points=None, dist=None, thr=4.5, verbose=1):
        from tqdm import tqdm
        gtgt = []
        acc0 = []
        acc1 = []
        prob = []
        if sb is not None:
            points = sb.get_ca_coords()
        if dist is None:  
            dist = torch.cdist(points, points) 
        
        n = len(points)
        dist = dist + torch.eye(n, device=self.device)*(thr+1)

        hist = []
        link_mat = torch.zeros_like(dist, device=self.device)
        # for i in tqdm(range(n)):
        for i in range(n):
            ind = torch.nonzero(dist[i,:]<=thr)[:,0]
            for j in ind:
                j = j.item()
                if (i,j) in hist or (j,i) in hist:
                    continue
                else:
                    hist.append((i,j))
                    hist.append((j,i))
                # print(i,j)
                if verbose>=1:
                    if sb is not None:
                        gt = int(sb.resnums[j]-sb.resnums[i]<=1)
                    else:
                        gt = int(j-i<=1)
                dd = self.get_density_between(points[i], points[j])
                if verbose>=2:
                    print(dd)

                if len(dd)>0:
                    
                    mi,ind = dd.min(0)
                    me = torch.stack((dd[0],dd[-1]))
                    lo = (mi>=(me.mean() - me.std())).long()
                    if lo==0 and (mi>self.meanp1s).long() ==1:
                        gl=1
                    else:
                        gl=lo
                    pb = mi/(me.mean() - me.std())
                    if pb>=1.0 or ind==0 or ind==len(dd)-1:
                        pb= 1.0
                    else:
                        pb = (1/(1+1000*torch.exp(-12*pb))).item()
                else:
                    gl = 0
                    pb = 0.0

                
                link_mat[i,j] = pb
                link_mat[j,i] = pb
                if verbose>=1:
                    gtgt.append( gt)
                    acc0.append( int(gt==gl))
                    prob.append( pb)
                if verbose>=2:
                    print("{} {} {} {} {:.2f} {:>6.3f} {:>6.3f}  {:>6.3f} ".format(
                        sb.resnums[i], 
                        sb.resnums[j], 
                        gt,
                        gl,
                        pb,
                        mi.item(), 
                        me.mean().item(), 
                        me.std().item(), 
                        )
                        )
        if verbose>=1:
            pos = np.array(gtgt) * np.array(prob)
            neg = (1-np.array(gtgt)) * np.array(prob)
            print( "acc: {:.4f} pos: {:.4f} {:d} neg: {:.4f} {:d}".format(
                np.array(acc0).mean(), 
                pos[pos.nonzero()].mean(),  
                np.array(gtgt).sum(),
                neg[neg.nonzero()].mean(),
                (1-np.array(gtgt)).sum(),
                neg[neg.nonzero()].mean(),
                )
            )
            # print(self)   
        return link_mat
    
    def get_linkage_matrix(self, sb=None, points=None, dist=None, thr=4.5, verbose=1):
        # from tqdm import tqdm
        gtgt = []
        acc0 = []
        acc1 = []
        prob = []
        if sb is not None:
            points = sb.get_ca_coords()
        if dist is None:  
            dist = torch.cdist(points, points) 
        
        n = len(points)
        dist = dist + torch.eye(n, device=self.device)*(thr+1)

        hist = []
        for i in range(n):
            ind = torch.nonzero(dist[i,:]<=thr)[:,0]
            for j in ind:
                j = j.item()
                if (i,j) in hist or (j,i) in hist:
                    continue
                else:
                    hist.append((i,j))
                    hist.append((j,i))
                # print(i,j)
                if verbose>=1:
                    if sb is not None:
                        gt = int(sb.resnums[j]-sb.resnums[i]<=1)
                    else:
                        gt = int(j-i<=1)
                dd = self.get_density_between(points[i], points[j])
                if verbose>=2:
                    print(dd)

                if len(dd)>0:
                    
                    mi,ind = dd.min(0)
                    me = torch.stack((dd[0],dd[-1]))
                    lo = (mi>=(me.mean() - me.std())).long()
                    if lo==0 and (mi>self.meanp1s).long() ==1:
                        gl=1
                    else:
                        gl=lo
                    pb = mi/(me.mean() - me.std())
                    if pb>=1.0 or ind==0 or ind==len(dd)-1:
                        pb= 1.0
                    else:
                        pb = (1/(1+1000*torch.exp(-12*pb))).item()
                else:
                    gl = 0
                    pb = 0.0

                
                dist[i,j] += (1-pb)*thr
                dist[j,i] += (1-pb)*thr
                if verbose>=1:
                    gtgt.append( gt)
                    acc0.append( int(gt==gl))
                    prob.append( pb)
                if verbose>=2:
                    print("{} {} {} {} {:.2f} {:>6.3f} {:>6.3f}  {:>6.3f} ".format(
                        sb.resnums[i], 
                        sb.resnums[j], 
                        gt,
                        gl,
                        pb,
                        mi.item(), 
                        me.mean().item(), 
                        me.std().item(), 
                        )
                        )
        if verbose>=1:
            pos = np.array(gtgt) * np.array(prob)
            neg = (1-np.array(gtgt)) * np.array(prob)
            print( "acc: {:.4f} pos: {:.4f} {:d} neg: {:.4f} {:d}".format(
                np.array(acc0).mean(), 
                pos[pos.nonzero()].mean(),  
                np.array(gtgt).sum(),
                neg[neg.nonzero()].mean(),
                (1-np.array(gtgt)).sum(),
                neg[neg.nonzero()].mean(),
                )
            )
            # print(self)   
        return dist

    def get_density_between(self, p0, p1):
        def diag_ps(a, e):
            val, ind = torch.max(torch.abs(e - a), 0)
            if val ==0:
                return torch.stack([a]).long()
            elif val ==1:
                return torch.stack([a, e]).long()
            else:
                # print(a_i[ind], e_i[ind]+1)
                if e[ind]+1 - a[ind] > 0:
                    s = 1
                else:
                    s = -1 
                x = torch.arange(a[ind], e[ind]+s, s).to(a.device)
                t = (x - a[ind]) / val
                # import pdb;pdb.set_trace()
                return torch.round(( s * t.unsqueeze(dim=1)*(e - a).unsqueeze(dim=0) + a)).long()
        dp0 = torch.round(p0/self.apix - self.offset)#.long()
        dp1 = torch.round(p1/self.apix - self.offset)#.long()
        # dp0, dp1 = torch.tensor([0.0,0.0,0.0,]), torch.tensor([3.0,3.0,3.0,])
        dp = diag_ps(dp0, dp1)#.reshape(1,3)
        # import pdb;pdb.set_trace()
        dd = []
        # print(dp0,dp1)
        # print(dp)
        for i in range(dp.shape[0]):
            d = self.get_density_at(dp[i])
            # if d is None or (i==0 or i==dp.shape[0]-1) and d < self.mean:
            if d is None :
                continue
            dd.append(d)
        return torch.tensor(dd, device=self.device)
        # return dd

    def get_density_at_ast(self, p):
        dp = torch.round(p/self.apix - self.offset).long()
        return self.get_density_at(dp)
        
    def get_density_at(self, dp):
        if (self.size - 1 - dp).min()>=0:
            return self.density[dp[0], dp[1], dp[2]]
        else:
            return None

    

    def set_offset(self, offset):
        if self.datatype == "numpy":
            if isinstance(offset, tuple) or isinstance(offset, list):
                self.offset = np.array(offset)
            else:
                self.offset = offset
        else:
            if isinstance(offset, torch.Tensor):
                self.offset = offset
            elif isinstance(offset, np.ndarray) or isinstance(offset, tuple) or isinstance(offset, list):
                self.offset = torch.tensor(offset).to(self.device)
            else:
                raise "error data type of offset {}".format(type(offset))
                # self.offset=self.offset.to(torch.float32)

    def get_offset(self):
        return self.offset

    def set_apix(self, apix):
        self.apix = apix
        self.voxel_size = apix

    # from EMmap
    def set_vox_size(self, thr=0.0, voxel_size=7.0):
        """Set the voxel size according to the given threshold and granularity

        Args:
            thr (float, optional): preset threshold for density cutoff. Defaults to 0.
            voxel_size (float, optional): the granularity of the voxel in terms of angstroms. Defaults to 7.

        """

        if thr is None:
            thr = self.thr
        elif self.thr is None:
            self.thr = thr

        # if th < 0 add th to all value
        if thr < 0:
            self.density = self.density - thr
            thr = 0.0

        # zero all the values less than threshold
        self.density[self.density < thr] = 0.0

        # calculate maximum distance for non-zero entries
        non_zero_index_list = np.array(np.nonzero(self.density)).T
        # print(f"self.density: {self.density.shape}")

        if len(non_zero_index_list) == 0:
            dmax = 0
        else:
            d2_list = np.linalg.norm(non_zero_index_list - np.array(self.cent), axis=1)
            dmax = np.max(d2_list)

        # set new center
        self.new_cent = self.cent * self.xwidth + self.offset

        tmp_size = 2 * dmax * self.xwidth / voxel_size

        # get the best size suitable for fft operation
        from pyfftw import pyfftw

        new_dim = pyfftw.next_fast_len(int(tmp_size))

        # set new origins
        self.new_orig = self.new_cent - 0.5 * new_dim * voxel_size
        self.new_dim = new_dim
        self.new_width = voxel_size




    def resample_and_vec(self, dreso=16.0):
        """
        The resample_and_vec function takes a map and resamples it to the desired resolution.
        It also calculates the vectors needed for calculating the DOT score.
        The input parameters are:

        :param dreso: Set the resolution of the map
        :param density_map: Pass in a density map that is used to mask the data
        :return: The resampled data, the vectors and map statistics
        """
        src_dims = np.array((self.xdim, self.ydim, self.zdim))

        start_time = time.time()
        # res_data, res_vec, res_ss_data = do_resample_and_vec(
        #     self.xwidth,
        #     self.offset,
        #     src_dims,
        #     self.density,
        #     self.new_width,
        #     self.new_orig,
        #     self.new_dim,
        #     dreso,
        #     self.ss_data,
        # )


        # end_time = time.time()
        # print(f"Serial execution time: {end_time - start_time:.4f} seconds")
        start_time = time.time()
        if isinstance(self.density, torch.Tensor):
            density = self.density.detach().cpu().numpy()
        else:
            density = self.density
        if isinstance(self.offset, torch.Tensor):
            offset = self.offset.detach().cpu().numpy()
        else:
            offset = self.offset
        if isinstance(self.new_orig, torch.Tensor):
            new_orig = self.new_orig.detach().cpu().numpy()
        else:
            new_orig = self.new_orig
        res_data, res_vec = do_resample_and_vec_para(
            self.xwidth,
            offset,
            src_dims,
            density,
            self.new_width,
            new_orig,
            self.new_dim,
            dreso,
        )

        end_time = time.time()
        # print(f"para execution time: {end_time - start_time:.4f} seconds")

        # res_data, res_vec, res_ss_data = do_resample_and_vec_fast(
        #     self.xwidth,
        #     self.offset,
        #     src_dims,
        #     self.density,
        #     self.new_width,
        #     self.new_orig,
        #     self.new_dim,
        #     dreso,
        #     self.ss_data,
        # )
        # end_time = time.time()
        # print(f"fast execution time: {end_time - start_time:.4f} seconds")

        # remove nan values
        res_data[np.isnan(res_data)] = 0.0
        res_vec[np.isnan(res_vec)] = 0.0
        

        # calculate map statistics
        density_sum = np.sum(res_data)
        count = np.count_nonzero(res_data)
        ave = np.mean(res_data[res_data > 0])
        std = np.linalg.norm(res_data[res_data > 0])
        std_norm_ave = np.linalg.norm(res_data[res_data > 0] - ave)

       
        res_ss_data = None
        self.new_data = res_data
        self.vec = res_vec
        self.new_ss_data = res_ss_data
        self.dsum = density_sum
        self.Nact = count
        self.ave = ave
        self.std = std
        self.std_norm_ave = std_norm_ave
    def get_apix(self):
        return self.apix
    
    def get_apix_3(self):
        vs = (torch.ones_like(self.offset)*self.voxel_size).to(self.device)
        return vs

    def set_ispg(self, ispg):
        self.ispg = ispg

    def get_ispg(self):
        return self.ispg

    def get_info(self):
        return np.array(
            [
                self.density.shape[0],
                self.density.shape[1],
                self.density.shape[2],
                self.apix,
                self.apix,
                self.apix,
                self.offset[0],
                self.offset[1],
                self.offset[2],
            ]
        )

    def is_empty(self, density):
        if np.isnan(density).any():
            return True
        elif density.max() == density.min() or np.isclose(density,0.0).all():
            return True
        else:
            return False

    def norm(self,t=1):
        data = self.density
        if t==1 and isinstance(data, np.ndarray):

            # norm_log_mean_2s:
            # TODO: norm
            # data = deepcopy(density)
            mean = np.mean(data)
            # std  = np.std(data)
            data[data<=mean] = 0.0

            nonzero_mean = np.nanmean(np.where(np.isclose(data,0.0), np.nan, data)) 
            nonzero_std  = np.nanstd(np.where(np.isclose(data,0.0), np.nan, data)) 
            
            data = data / (nonzero_mean + 2*nonzero_std)
            if np.isnan(data).any():
                return 
            tmp = data[ (data<1.0) & (data>0) ]
            data[ (data<1.0) & (data>0) ] = (tmp - tmp.min())/(tmp.max() - tmp.min()) 
            data[data>1.0] = 1 + (1/(1+np.exp(-data[data>1.0]+1)) - 0.5)*2
            self.density = data
        elif t==2 and isinstance(data, torch.Tensor):
            # mean = torch.mean(data)
            # # std  = np.std(data)
            # data[data<=mean] = 0.0

            # nonzero_mean = np.nanmean(np.where(np.isclose(data,0.0), np.nan, data)) 
            # nonzero_std  = np.nanstd(np.where(np.isclose(data,0.0), np.nan, data)) 
            
            # data = data / (nonzero_mean + 2*nonzero_std)
            # if np.isnan(data).any():
            #     return 
            # tmp = data[ (data<1.0) & (data>0) ]
            # data[ (data<1.0) & (data>0) ] = (tmp - tmp.min())/(tmp.max() - tmp.min()) 
            # data[data>1.0] = 1 + (1/(1+np.exp(-data[data>1.0]+1)) - 0.5)*2
            self.density = (data - data.mean())/ data.std()
        else:
            raise "wrong data type"
    
    def pad(self, cube_width, return_mask=False, no_padding=False, scale_factor=4):
        target_shape = list(self.density.shape)
        for i in range(len(target_shape)):
            if no_padding:
                target_shape[i] = target_shape[i] + (scale_factor - target_shape[i] % scale_factor)
            else:
                if target_shape[i] < cube_width:
                    target_shape[i] = cube_width

        value = self.density.min()
        cubes = self.density
        if isinstance(cubes, np.ndarray):
            m = np.array(target_shape) - cubes.shape
            mask = np.ones(target_shape)
            if m[0] > 0:
                b = np.zeros([m[0], cubes.shape[1], cubes.shape[2]]) + value
                mask[cubes.shape[0]:,:,:] = 0
                cubes = np.concatenate((cubes, b), axis=0)
            if m[1] > 0:
                b = np.zeros([cubes.shape[0], m[1], cubes.shape[2]]) + value
                mask[:,cubes.shape[1]:,:] = 0
                cubes = np.concatenate((cubes, b), axis=1)
            if m[2] > 0:
                b = np.zeros([cubes.shape[0], cubes.shape[1], m[2]]) + value
                mask[:,:,cubes.shape[2]:] = 0
                cubes = np.concatenate((cubes, b), axis=2)
        elif isinstance(cubes, torch.Tensor):
            m = (torch.tensor(target_shape) - torch.tensor(cubes.shape)).int()
            mask = torch.ones(target_shape)
            if m[0] > 0:
                b = torch.zeros([m[0], cubes.shape[1], cubes.shape[2]]) + value
                mask[cubes.shape[0]:,:,:] = 0
                cubes = torch.cat((cubes, b), dim=0)
            if m[1] > 0:
                b = torch.zeros([cubes.shape[0], m[1], cubes.shape[2]]) + value
                mask[:,cubes.shape[1]:,:] = 0
                cubes = torch.cat((cubes, b), dim=1)
            if m[2] > 0:
                b = torch.zeros([cubes.shape[0], cubes.shape[1], m[2]]) + value
                mask[:,:,cubes.shape[2]:] = 0
                cubes = torch.cat((cubes, b), dim=2)
        else:
            raise "wrong data type"
        if return_mask:
            return cubes, mask
        else:
            return cubes
        
    def clip0(self, clip_ratio=0.01 , clip_thr=0.0):
        # if pdb_path is not None and os.path.exists(pdb_path):
        #     b_min,b_max = get_box(pdb_path, isreal, offset, voxel_size)
        #     # suffix += "_clip"
        #     print("Cliping `empty` region {} - {} by PDB file {}".format(b_min,b_max, pdb_path))
        # else:
        data = self.density
        dsize = list(data.shape)
        if clip_thr == 0.0:
            thr = data.mean()+data.std()
        else:
            thr = clip_thr
        aa = [ ((data[i]>thr).sum()< clip_ratio*data[i].numel()).item() for i in range(data.shape[0]) ]
        bb = [ ((data[:,i,:]>thr).sum()< clip_ratio*data[:,i,:].numel()).item() for i in range(data.shape[1]) ]
        cc = [ ((data[:,:,i]>thr).sum()< clip_ratio*data[:,:,i].numel()).item() for i in range(data.shape[2]) ]
        print(aa)
        print(bb)
        print(cc)
        # import pdb; pdb.set_trace()
        b_min = [0,0,0]
        b_max = list(data.shape)
        try:
            b_min[0] = aa.index(0)
        except:
            print("all z !!!")
        b_max[0] = data.shape[0] - (sum(aa)-b_min[0])

        try:
            b_min[1] = bb.index(0)
        except:
            print("all z !!!")
        b_max[1] = data.shape[1] - (sum(bb)-b_min[1])
        try:
            b_min[2] = cc.index(0)
        except:
            print("all z !!!")
        b_max[2] = data.shape[2] - (sum(cc)-b_min[2])
        # print("Cliping `empty` region {} - {} by estimation... ".format(b_min,b_max))
        x0,x1 = max(0, b_min[0]-3), min(dsize[0], b_max[0]+3)
        y0,y1 = max(0, b_min[1]-3), min(dsize[1], b_max[1]+3)
        z0,z1 = max(0, b_min[2]-3), min(dsize[2], b_max[2]+3)
        
        self.density = data[x0:x1, y0:y1, z0:z1]
        
        self.offset[0] = self.offset[0]+x0
        self.offset[1] = self.offset[1]+y0
        self.offset[2] = self.offset[2]+z0
    
    def __clip__(self, clip_ratio=0.001 , clip_thr=0.0):
        # if pdb_path is not None and os.path.exists(pdb_path):
        #     b_min,b_max = get_box(pdb_path, isreal, offset, voxel_size)
        #     # suffix += "_clip"
        #     print("Cliping `empty` region {} - {} by PDB file {}".format(b_min,b_max, pdb_path))
        # else:
        data = deepcopy(self.density)
        dsize = list(data.shape)
        if clip_thr == 0.0:
            # thr = data.mean()#+data.std()
            thr = self.meanp1s #+data.std()
            # print("use mean1s")
        else:
            thr = clip_thr
        if isinstance(data, torch.Tensor):
            aa = [ ((data[i]>thr).sum()< clip_ratio*data[i].numel()).item() for i in range(data.shape[0]) ]
            bb = [ ((data[:,i,:]>thr).sum()< clip_ratio*data[:,i,:].numel()).item() for i in range(data.shape[1]) ]
            cc = [ ((data[:,:,i]>thr).sum()< clip_ratio*data[:,:,i].numel()).item() for i in range(data.shape[2]) ]
        else:
            aa = [ (data[i]>thr).sum()< clip_ratio*data[i].size for i in range(data.shape[0]) ]
            bb = [ (data[:,i,:]>thr).sum()< clip_ratio*data[:,i,:].size for i in range(data.shape[1]) ]
            cc = [ (data[:,:,i]>thr).sum()< clip_ratio*data[:,:,i].size for i in range(data.shape[2]) ]
        if self.verbose>0:
            print(aa)
            print(bb)
            print(cc)
        # import pdb; pdb.set_trace()
        b_min = [0,0,0]
        b_max = list(data.shape)
        try:
            b_min[0] = aa.index(0)
        except:
            print("all x !!!")
        b_max[0] = data.shape[0] - (sum(aa)-b_min[0])

        try:
            b_min[1] = bb.index(0)
        except:
            print("all y !!!")
        b_max[1] = data.shape[1] - (sum(bb)-b_min[1])
        try:
            b_min[2] = cc.index(0)
        except:
            print("all z !!!")
        b_max[2] = data.shape[2] - (sum(cc)-b_min[2])
        # print("Cliping `empty` region {} - {} by estimation... ".format(b_min,b_max))
        x0,x1 = max(0, b_min[0]-3), min(dsize[0], b_max[0]+3)
        y0,y1 = max(0, b_min[1]-3), min(dsize[1], b_max[1]+3)
        z0,z1 = max(0, b_min[2]-3), min(dsize[2], b_max[2]+3)
        
        density = data[x0:x1, y0:y1, z0:z1]

        offset = deepcopy(self.offset)
        offset[0] = self.offset[0]+x0
        offset[1] = self.offset[1]+y0
        offset[2] = self.offset[2]+z0
        return density, offset

    def __clip__mask(self, msk_den):
        # if pdb_path is not None and os.path.exists(pdb_path):
        #     b_min,b_max = get_box(pdb_path, isreal, offset, voxel_size)
        #     # suffix += "_clip"
        #     print("Cliping `empty` region {} - {} by PDB file {}".format(b_min,b_max, pdb_path))
        # else:
        data = deepcopy(msk_den.density)
        dsize = list(data.shape)
        
        thr = 1
        if isinstance(data, torch.Tensor):
            aa = [ ((data[i]>=thr).sum()==0).item() for i in range(data.shape[0]) ]
            bb = [ ((data[:,i,:]>=thr).sum()==0).item() for i in range(data.shape[1]) ]
            cc = [ ((data[:,:,i]>=thr).sum()==0).item() for i in range(data.shape[2]) ]
        else:
            aa = [ (data[i]>=thr).sum()==0 for i in range(data.shape[0]) ]
            bb = [ (data[:,i,:]>=thr).sum() ==0 for i in range(data.shape[1]) ]
            cc = [ (data[:,:,i]>=thr).sum() ==0 for i in range(data.shape[2]) ]
        if self.verbose>0:
            print(aa)
            print(bb)
            print(cc)
        # import pdb; pdb.set_trace()
        b_min = [0,0,0]
        b_max = list(data.shape)
        try:
            b_min[0] = aa.index(0)
        except:
            print("all x !!!")
        b_max[0] = data.shape[0] - (sum(aa)-b_min[0])

        try:
            b_min[1] = bb.index(0)
        except:
            print("all y !!!")
        b_max[1] = data.shape[1] - (sum(bb)-b_min[1])
        try:
            b_min[2] = cc.index(0)
        except:
            print("all z !!!")
        b_max[2] = data.shape[2] - (sum(cc)-b_min[2])
        # print("Cliping `empty` region {} - {} by estimation... ".format(b_min,b_max))
        x0,x1 = max(0, b_min[0]-3), min(dsize[0], b_max[0]+3)
        y0,y1 = max(0, b_min[1]-3), min(dsize[1], b_max[1]+3)
        z0,z1 = max(0, b_min[2]-3), min(dsize[2], b_max[2]+3)
        
        density = self.density[x0:x1, y0:y1, z0:z1]

        offset = deepcopy(self.offset)
        offset[0] = self.offset[0]+x0
        offset[1] = self.offset[1]+y0
        offset[2] = self.offset[2]+z0
        return density, offset
    
    def clip(self, clip_ratio=0.01 , clip_thr=0.0, use_mask=None):
        if use_mask is not None:
            density, offset = self.__clip__mask(use_mask)
        else:
            density, offset = self.__clip__(clip_ratio=clip_ratio , clip_thr=clip_thr)
            # import pdb;pdb.set_trace()
            times = 0
            while self.is_empty(density) and times<3:
                print("clip into empty density, clip_ratio: {} ({}).".format(clip_ratio, times))
                clip_ratio = clip_ratio*0.1
                density, offset = self.__clip__(clip_ratio=clip_ratio , clip_thr=clip_thr)
                times += 1
        self.density = density
        self.offset = offset
        self.set_stats()
    # 将voxel_size转为指定大小
    
    def scale(self, apix=1.0):
        scale_ratio = self.apix / apix
        if not np.allclose(scale_ratio, 1.0):
            if isinstance(self.density, torch.Tensor):
                # PyTorch处理，使用GPU加速的三线性插值
                original_shape = self.density.shape
                # 计算各维度新尺寸，保持与scipy.zoom一致的尺寸
                new_size = [int(round(d * scale_ratio)) for d in original_shape]
                # 添加batch和channel维度以适应interpolate
                input_tensor = self.density.unsqueeze(0).unsqueeze(0)
                new_density = torch.nn.functional.interpolate(
                    input_tensor,
                    size=new_size,
                    mode='trilinear',
                    align_corners=False
                )
                # 移除添加的维度并确保与原数据设备和类型一致
                new_density = new_density.squeeze(0).squeeze(0).to(self.density)
            # if isinstance(self.density, torch.Tensor):
            #     # from torch.nn.functional import interpolate
            #     # new_density = interpolate(self.density, scale_factor=scale_ratio, mode='linear')
            #     offset = self.offset
            #     if self.density.is_cuda:
            #         density = self.density.cpu().numpy()
            #         offset  = self.offset.cpu().numpy()
            #     else:
            #         density = self.density.numpy()
            #         offset  = self.offset.numpy()
            #     new_density = nd.interpolation.zoom(density, scale_ratio)
            elif isinstance(self.density, np.ndarray):
                new_density = nd.interpolation.zoom(self.density, scale_ratio)
                # offset = self.offset
            self.set_density(new_density)
            # self.set_offset(offset * scale_ratio)
            # keep using the original offset
            self.set_offset(self.offset)
        self.set_apix(apix)
        self.set_stats()

    # def split(self):
    #     # 
    def cos_sim(self, mol_den):
        t_ov, m_ov = self.overlap_right(mol_den)
        # t_ov, m_ov = self.overlap(mol_den)
        cs = torch.nn.functional.cosine_similarity(t_ov.reshape(1,-1), m_ov.reshape(1,-1))
        return cs

    def cross_corr(self, mol_den):
        t_ov, m_ov = self.overlap_right(mol_den)
        # t_ov, m_ov = self.overlap(mol_den)
        cc = xcorr(t_ov.reshape(-1).numpy(), m_ov.reshape(-1).numpy())
        return cc

    # def overlap(self, mol_den):
    #     tgt_den = self
    #     device  = tgt_den.density.device
    #     t_o, t_e, m_o, m_e = self.get_overlap_box(mol_den)

    #     t_ov = torch.zeros((nwhl[0], nwhl[1], nwhl[2]), device=device)
    #     m_ov = torch.zeros((nwhl[0], nwhl[1], nwhl[2]), device=device)

    #     t_ov[t_o[0]:t_e[0], t_o[1]:t_e[1], t_o[2]:t_e[2]] = tgt_den.density
    #     m_ov[m_o[0]:m_e[0], m_o[1]:m_e[1], m_o[2]:m_e[2]] = mol_den.density
        
    #     return t_ov.reshape(1,-1), m_ov.reshape(1,-1)

    def get_overlap_box(self, mol_den):
        tgt_den = self
        device  = tgt_den.density.device
        tgt_off = (tgt_den.get_offset()/tgt_den.apix).int()
        mol_off = (mol_den.get_offset()/mol_den.apix).int()
        t_s = tgt_den.shape
        m_s = mol_den.shape

        t_whl = torch.tensor(t_s, device=device).int()
        m_whl = torch.tensor(m_s, device=device).int()

        t_box = torch.cat((tgt_off, tgt_off + t_whl))
        m_box = torch.cat((mol_off, mol_off + m_whl))
        bb     = torch.stack((t_box,m_box))
        bl,_ = bb[:,:3].max(dim=0)
        br,_ = bb[:,3:].min(dim=0)
        nwhl   = br - bl 

        t_o = bl - tgt_off
        m_o = bl - mol_off

        t_e = t_o + nwhl
        m_e = m_o + nwhl
        return t_o, t_e, m_o, m_e

    def overlap_right(self, mol_den):
        tgt_den = self
        if self.datatype == "numpy":
            self.to_torch()
            device  = tgt_den.density.device
            # breakpoint()
        if mol_den.datatype == "numpy":
            mol_den.to_torch()
        device  = tgt_den.density.device
        t_o, t_e, m_o, m_e = self.get_overlap_box(mol_den)

        t_ov = torch.zeros_like(mol_den.density, device=device)
        s0 = t_ov[m_o[0]:m_e[0], m_o[1]:m_e[1], m_o[2]:m_e[2]].shape
        s1 = tgt_den.density[t_o[0]:t_e[0], t_o[1]:t_e[1], t_o[2]:t_e[2]].shape
        if s0 == s1:
            t_ov[m_o[0]:m_e[0], m_o[1]:m_e[1], m_o[2]:m_e[2]] = tgt_den.density[t_o[0]:t_e[0], t_o[1]:t_e[1], t_o[2]:t_e[2]] 
            m_ov = mol_den.density.reshape(-1)
            t_ov = t_ov.reshape(-1)[m_ov>0]
            m_ov = m_ov[m_ov>0]
            return t_ov.reshape(1,-1), m_ov.reshape(1,-1)
        else:
            print("warning!!! two different shape: ", s0, s1)
            return torch.zeros(2,2).reshape(1,-1), torch.ones(2,2).reshape(1,-1)

    @staticmethod
    def get_cc(tgt_den, mol_den):
        t_ov, m_ov = tgt_den.overlap_right(mol_den)

        # loss_den_cos = 1 - F.cosine_similarity(t_ov.reshape(1, -1), m_ov.reshape(1, -1))[0]

        ## MSE loss
        # t_ov_norm = (t_ov - t_ov.mean()) / t_ov.std()
        # m_ov_norm = (m_ov - m_ov.mean()) / m_ov.std()
        # loss_den_mse = F.mse_loss(t_ov_norm, m_ov_norm)

        ## CC loss
        t_ov_1 = t_ov - t_ov.mean()
        m_ov_1 = m_ov - m_ov.mean()
        CC = (t_ov_1 * m_ov_1).sum() / ((t_ov_1**2).sum().sqrt() * (m_ov_1**2).sum().sqrt())
        # loss_den_cc = 1 - CC
        # return loss_den_cos, loss_den_mse, loss_den_cc
    
        return CC


    def overlap_left(self, mol_den):
        tgt_den = self
        device  = tgt_den.device
        tgt_off = tgt_den.get_offset().int()
        mol_off = mol_den.get_offset().int()
        t_s = tgt_den.shape
        m_s = mol_den.shape

        t_whl = torch.tensor(t_s, device=device)
        m_whl = torch.tensor(m_s, device=device)

        t_box = torch.cat((tgt_off, tgt_off + t_whl))
        m_box = torch.cat((mol_off, mol_off + m_whl))
        
        # bb     = torch.stack((tgt_off, mol_off))
        # bmin,_ = bb[:,:3].min(dim=0)
        bb     = torch.stack((t_box,m_box))
        bl,_ = bb[:,:3].max(dim=0)
        br,_ = bb[:,3:].min(dim=0)
        nwhl   = br - bl 

        # ww     = torch.stack((t_whl, m_whl))
        # wmin,_ = ww[:,:3].min(dim=0)
        # bmax,_ = bb[:,3:].max(dim=0)
        # nwhl   = bmax - bmin + 1

        t_o = bl - tgt_off
        m_o = bl - mol_off

        # t_o = t_box[:3] - bmin
        # m_o = msk_off.int() - tgt_off.int()

        t_e = t_o + nwhl
        m_e = m_o + nwhl

        m_ov = torch.zeros_like(tgt_den.density, device=device)
        # import pdb;pdb.set_trace()
        m_ov[t_o[0]:t_e[0], t_o[1]:t_e[1], t_o[2]:t_e[2]] = mol_den.density[m_o[0]:m_e[0], m_o[1]:m_e[1], m_o[2]:m_e[2]]
        t_ov = tgt_den.density.reshape(-1)
        m_ov = m_ov.reshape(-1)[t_ov>0]
        t_ov = t_ov[t_ov>0]
        return t_ov.reshape(1,-1), m_ov.reshape(1,-1)

    def mask(self, msk_den, keep_origin=False):
        if self.datatype != 'torch':
            self.to_torch()
        tgt_den = self
        device  = tgt_den.device
        tgt_off = tgt_den.get_offset().int()
        msk_off = msk_den.get_offset().int()
        t_s = tgt_den.shape
        m_s = msk_den.shape

        t_whl = torch.tensor(t_s, device=device)
        m_whl = torch.tensor(m_s, device=device)

        bb     = torch.stack((tgt_off, msk_off))
        bmin,_ = bb[:,:3].max(dim=0)

        ww     = torch.stack((t_whl, m_whl))
        bmax,_ = (bb+ww)[:,:3].min(dim=0)
        nwhl   = bmax - bmin

        t_o =  bmin - tgt_off
        m_o =  bmin - msk_off

        t_e = t_o + nwhl 
        m_e = m_o + nwhl 
        
        # what ??????
        tgt_region = tgt_den.density[t_o[0]:t_e[0], t_o[1]:t_e[1], t_o[2]:t_e[2]]
        msk_region = msk_den.density[m_o[0]:m_e[0], m_o[1]:m_e[1], m_o[2]:m_e[2]]

        s0 = tgt_region.shape
        s1 = msk_region.shape
        if s0 == s1:
            msk_density = tgt_region * msk_region
            if keep_origin:
                tgt_den.density[t_o[0]:t_e[0], t_o[1]:t_e[1], t_o[2]:t_e[2]] = msk_density
                # import pdb;pdb.set_trace()
                return tgt_den.density, tgt_off
            else:
                return msk_density, bmin
        else:
            return torch.empty(0), bmin
    
    def mask_box(self, box_min, box_max, keep_origin=False):
        if self.datatype != 'torch':
            self.to_torch()
        tgt_den = self
        device  = tgt_den.device
        tgt_off = tgt_den.get_offset().int()
        # msk_off = msk_den.get_offset().int()
        t_s = tgt_den.shape
        # m_s = msk_den.shape

        box_min = box_min.int()
        box_max = box_max.int()

        t_whl = torch.tensor(t_s, device=device)
        m_whl = torch.tensor(box_max-box_min, device=device)

        bb     = torch.stack((tgt_off, box_min))
        bmin,_ = bb[:,:3].max(dim=0)

        ww     = torch.stack((t_whl, m_whl))
        bmax,_ = (bb+ww)[:,:3].min(dim=0)
        nwhl   = bmax - bmin

        t_o =  bmin - tgt_off
        m_o =  bmin - box_min

        t_e = t_o + nwhl 
        m_e = m_o + nwhl 
        
        # what ??????
        tgt_region = tgt_den.density[t_o[0]:t_e[0], t_o[1]:t_e[1], t_o[2]:t_e[2]]
        # msk_region = msk_den.density[m_o[0]:m_e[0], m_o[1]:m_e[1], m_o[2]:m_e[2]]
        # msk_density = tgt_region * msk_region
        if keep_origin:
            tgt_den.density = torch.zeros_like(tgt_den.density)
            tgt_den.density[t_o[0]:t_e[0], t_o[1]:t_e[1], t_o[2]:t_e[2]] = tgt_region
            # import pdb;pdb.set_trace()
            return tgt_den.density, tgt_off
        else:
            return tgt_region, bmin

    def int(self, var):
        if isinstance(var, torch.Tensor):
            return var.int()
        else:
            return var.astype(int)

    def save(self, map_path):
        self.path = map_path
        if self.parser =="mrc":
            self.save_mrc_new(map_path, self.density, self.offset, self.apix, self.ispg)
        else:
            self.save_mrc(map_path, self.density, self.offset, self.apix, self.ispg)
    
    @staticmethod
    def save_mrc_new(map_path, data, offset=(0.0, 0.0, 0.0), apix=1.0, ispg=1): 
        from .mrc import write
        if isinstance(data, torch.Tensor):
            if data.is_cuda:
                data= data.cpu()
            data = data.detach().numpy()
        if type(data[0,0,0])!=np.float32:
            data = data.astype(np.float32)
        
        if isinstance(offset, torch.Tensor):
            if offset.is_cuda:
                offset = offset.cpu()
            offset = offset.detach().numpy()
        if isinstance(apix, torch.Tensor):
            if apix.is_cuda:
                apix = apix.cpu()
            apix = apix.detach().numpy()
        # elif len(apix)>1:
        #     apix = apix[0]

        # write(map_path, data.T, header=None, Apix=apix, nxyzstart=offset)
        write(map_path, data.T, header=None, Apix=apix, offset=offset)

    @staticmethod
    def save_mrc(map_path, data, offset=(0.0, 0.0, 0.0), apix=1.0, ispg=1): 
        import mrcfile

        
        if isinstance(data, torch.Tensor):
            if data.is_cuda:
                data= data.cpu()
            data = data.detach().numpy()
        if type(data[0,0,0])!=np.float32:
            data = data.astype(np.float32)
        
        if isinstance(offset, torch.Tensor):
            if offset.is_cuda:
                offset = offset.cpu()
            offset = offset.detach().numpy()
        if isinstance(apix, torch.Tensor):
            if apix.is_cuda:
                apix = apix.cpu()
            apix = apix.detach().numpy()[0]
        # print(voxel_size)
        # import pdb;pdb.set_trace()
        new_map = mrcfile.new(map_path, overwrite=True)
        new_map.set_data(data.T)
        new_map.header.nx = data.shape[0]
        new_map.header.ny = data.shape[1]
        new_map.header.nz = data.shape[2]
        new_map.header.nxstart  = offset[0]
        new_map.header.nystart  = offset[1]
        new_map.header.nzstart  = offset[2]
        new_map.header.mapc = 1
        new_map.header.mapr = 2
        new_map.header.maps = 3
        new_map.header.cella.x = data.shape[0] * apix
        new_map.header.cella.y = data.shape[1] * apix
        new_map.header.cella.z = data.shape[2] * apix
        new_map.header.mx = data.shape[0]
        new_map.header.my = data.shape[1]
        new_map.header.mz = data.shape[2]
        new_map.header.ispg = 1
        new_map.header.nversion = 20190801
        new_map.header.label[1] = 'by CryoNet, Author: Kui Xu, xukui.cs@gmail.com, Tsinghua University.'
        new_map.header.label[2] = "{:.6f}, {:.6f}, {:.6f}".format(offset[0], offset[1], offset[2])
        new_map.header.label[3] = "apix: {:.6f}".format(apix)
        new_map.header.label[4] = "MODIFIED: {}".format(time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
        new_map.header.nlabl = 5
        new_map.close()
        # print('Map saved into: ',map_path)
