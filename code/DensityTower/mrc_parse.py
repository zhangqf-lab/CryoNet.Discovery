import numpy as np
import gzip, copy
import struct
from collections import OrderedDict

DTYPE_FOR_MODE = {0:np.int8,
                  1:np.int16,
                  2:np.float32,
                  3:'2h',
                  4:np.complex64,
                  6:np.uint16,
                  12:np.float16,
                  16:'3B'}
MODE_FOR_DTYPE = {vv:kk for kk,vv in DTYPE_FOR_MODE.items()}

class MRCHeader:
    FIELDS = ['nx','ny','nz',
              'mode',
              'nxstart','nystart','nzstart',
              'mx','my','mz',
              'xlen','ylen','zlen',
              'alpha','beta','gamma',
              'mapc','mapr','maps',
              'amin','amax','amean',
              'ispg','next','creatid',
              'nint','nreal',
              'imodStamp','imodFlags',
              'idtype','lens','nd1','nd2','vd1','vd2',
              'tilt_ox','tilt_oy','tilt_oz',
              'tilt_cx','tilt_cy','tilt_cz',
              'xorg','yorg','zorg',
              'cmap','stamp','rms',
              'nlabl','labels']
    FSTR = '3ii3i3i3f3f3i3f2ih30x2h20x2i6h6f3f4s4sfi800s'
    STRUCT = struct.Struct(FSTR)

    def __init__(self, header_values, extended_header=b''):
        self.fields = OrderedDict(zip(self.FIELDS,header_values))
        self.extended_header = extended_header
        self.D = self.fields['nx']
        self.dtype = DTYPE_FOR_MODE[self.fields['mode']]

    def __str__(self):
        return f'Header: {self.fields}\nExtended header: {self.extended_header}'

    @classmethod
    def parse(cls, fname):
        if fname[-3:] == ".gz":
            with gzip.open(fname,'rb') as f:
                header = cls(cls.STRUCT.unpack(f.read(1024)))
                extbytes = header.fields['next']
                extended_header = f.read(extbytes)
                header.extended_header = extended_header
        else:
            with open(fname,'rb') as f:
                header = cls(cls.STRUCT.unpack(f.read(1024)))
                extbytes = header.fields['next']
                extended_header = f.read(extbytes)
                header.extended_header = extended_header
        return header

    def get_crs(self):
        c = self.fields['mapc'] - 1
        r = self.fields['mapr'] - 1
        s = self.fields['maps'] - 1
        return [c, r, s]

    def get_offset(self):
        x = int(self.fields["nxstart"])
        y = int(self.fields["nystart"])
        z = int(self.fields["nzstart"])
        x0, y0, z0 = self.get_origin()
        apix = self.get_apix()
        crs = self.get_crs()
        starts = [x, y, z]
        return [starts[crs.index(axis)] + origin/apix
                for axis, origin in enumerate((x0, y0, z0))]

    def get_apix(self):
        return self.fields['xlen']/self.fields['mx']

    def get_origin(self):
        return self.fields['xorg'], self.fields['yorg'], self.fields['zorg']


class LazyImage:

    def __init__(self, fname, shape, dtype, offset):
        self.fname = fname
        self.shape = shape
        self.dtype = dtype
        self.offset = offset

    def get(self):
        with open(self.fname) as f:
            f.seek(self.offset)
            image = np.fromfile(f, dtype=self.dtype, count=np.product(self.shape)).reshape(self.shape)
        return image


def parse_mrc(fname, lazy=False):
    header = MRCHeader.parse(fname)

    extbytes = header.fields['next']
    start = 1024+extbytes

    dtype = header.dtype
    nz, ny, nx = header.fields['nz'], header.fields['ny'], header.fields['nx']
    if not lazy:
        if fname[-3:] == ".gz":
            with gzip.open(fname,'rb') as fh:
                fh.read(start)
                array = copy.deepcopy(np.frombuffer(fh.read(), dtype=dtype).reshape((nz,ny,nx)))
        else:
            with open(fname, 'rb') as fh:
                fh.read(start)
                array = np.fromfile(fh, dtype=dtype).reshape((nz,ny,nx))
    else:
        stride = dtype().itemsize*ny*nx
        array = [LazyImage(fname, (ny, nx), dtype, start+i*stride) for i in range(nz)]
    return array, header


class MRC:
    def __init__(self, fname):
        data, header = parse_mrc(fname)
        self.header = header
        self.headerf = header.fields
        self.ext_header = header.extended_header
        self.apix  = header.get_apix()
        crs = header.get_crs()
        if sorted(crs) != [0, 1, 2]:
            raise ValueError("MRC column, row and section axes must form an XYZ permutation")
        self.offset = header.get_offset()
        # data.T is in column, row, section order. Locate X, Y and Z in it.
        self.data = data.T.transpose(tuple(crs.index(axis) for axis in range(3)))
