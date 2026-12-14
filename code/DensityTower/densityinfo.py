import os
import numpy as np
import torch
from scipy import ndimage as nd


class DensityInfo:
    def __init__(self, mrc_path=None, density=None, offset=(0.0, 0.0, 0.0), apix=1.0, ispg=1, parser="mrc",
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
            self.set_offset(den_info['offset'])
            self.set_apix(den_info['apix'])
            self.set_ispg(den_info['ispg'])
        if stats:
            self.set_stats()
        self.shape = self.density.shape

    def __get_map_data__(self, mrc_path):
        if mrc_path.endswith(".npz"):
            if os.path.exists(mrc_path):
                return self.__get_map_data_from_npz__(mrc_path)
            else:
                mrc_path = mrc_path.replace(".npz",".mrc")
        assert os.path.exists(mrc_path), mrc_path+" not found!"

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

        offset = [x + x0/apix, y + y0/apix, z + z0/apix]
        offset = (offset[crs[0]], offset[crs[1]], offset[crs[2]])

        m_data = mapfile.data.T.transpose(crs[0],crs[1],crs[2])
        return {'density': m_data, 'offset': offset, 'apix': apix, 'ispg': 1}

    def __get_map_data_from_npz__(self, npz_path):
        if self.verbose>0:
            print("reading map file from: ", npz_path)
        blob = np.load(npz_path, allow_pickle=True)
        density_key = 'density'
        info = blob['densityinfo']
        apix = info[3]
        offset = info[6:9]
        return {'density': blob[density_key], 'offset': offset, 'apix': apix, 'ispg': 1}

    def __get_map_data_by_mrc__(self, mrc_path):
        if __package__:
            from .mrc_parse import MRC
        else:
            from mrc_parse import MRC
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
            else:
                raise "error data type of density {}".format(type(density))

    def get_density(self):
        return self.density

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

    def set_apix(self, apix):
        self.apix = apix
        self.voxel_size = apix

    def set_ispg(self, ispg):
        self.ispg = ispg

    def set_stats(self):
        self.density = self.density.float()
        self.mean  = self.density.mean()
        self.meanp = self.density[self.density>self.mean].mean()

        self.std   = self.density.std()
        self.stdp  = self.density[self.density>self.mean].std()

        self.mean1s = self.mean + self.std
        self.meanp1s = self.meanp + self.stdp

        self.min   = self.density.min()
        self.max   = self.density.max()

        self.size = torch.tensor(self.density.shape, device=self.device)

        self.shape = self.density.shape

    def scale(self, apix=1.0):
        scale_ratio = self.apix / apix
        if not np.allclose(scale_ratio, 1.0):
            if isinstance(self.density, torch.Tensor):
                offset = self.offset
                if self.density.is_cuda:
                    density = self.density.cpu().numpy()
                    offset  = self.offset.cpu().numpy()
                else:
                    density = self.density.numpy()
                    offset  = self.offset.numpy()
                new_density = nd.interpolation.zoom(density, scale_ratio)
            elif isinstance(self.density, np.ndarray):
                new_density = nd.interpolation.zoom(self.density, scale_ratio)
                offset = self.offset
            self.set_density(new_density)
            self.set_offset(offset * scale_ratio)
        self.set_apix(apix)
        self.set_stats()
