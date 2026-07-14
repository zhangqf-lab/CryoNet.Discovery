import pickle, copy
import sys
import torch
import numpy as np
from torch import nn

from model import SCUNet
from densityinfo import DensityInfo

torch.set_num_threads(30)

def cut_density(map_ori):
    map_ori = map_ori.numpy()
    m = map_ori.mean()
    u = map_ori.std()
    map_ori[map_ori <= m + 3 * u] = -10
    coords = np.array(np.where(map_ori > -10))
    if coords.shape[1] == 0:
        return 0, 0, 0, 0, 0, 0
    x_max = np.max(coords[0])+1
    y_max = np.max(coords[1])+1
    z_max = np.max(coords[2])+1
    x_min = np.min(coords[0])
    y_min = np.min(coords[1])
    z_min = np.min(coords[2])
    a0 = 1+np.max(coords[0]) - np.min(coords[0])
    a1 = 1+np.max(coords[1]) - np.min(coords[1])
    a2 = 1+np.max(coords[2]) - np.min(coords[2])
    if a0 % 2 != 0:
        x_max = x_max - a0 % 2
    if a1 % 2 != 0:
        y_max = y_max - a1 % 2
    if a2 % 2 != 0:
        z_max = z_max - a2 % 2

    return x_min, x_max, y_min, y_max, z_min, z_max

def conv_ConstantPad3d(data_map, min_value):
    shape_ori = data_map.shape
    shape_max = max(shape_ori)
    for i in range (1, 100):
        if shape_max <= 48 * i:
            shape_want = 48 * i
            break
    x_up = int((shape_want - shape_ori[0])/2)
    x_down = shape_want - shape_ori[0] - x_up
    y_up = int((shape_want - shape_ori[1])/2)
    y_down = shape_want - shape_ori[1] - y_up
    z_up = int((shape_want - shape_ori[2])/2)
    z_down = shape_want - shape_ori[2] - z_up
    ConstantPad = nn.ConstantPad3d(padding=(z_up, z_down, y_up, y_down, x_up, x_down), value=min_value)
    data1 = ConstantPad(data_map)

    return data1

@torch.no_grad()
def inference(model, emdb_file_name, device):
    model.eval()
    mrc_posi_i_obj = DensityInfo(mrc_path=emdb_file_name)
    mrc_posi_i_obj.scale(apix=1.0)
    data_x_posi_i = mrc_posi_i_obj.get_density()
    x_min, x_max, y_min, y_max, z_min, z_max = cut_density(copy.deepcopy(data_x_posi_i))
    if x_min==x_max or y_min==y_max or z_min==z_max:
        pass
    else:
        data_x_posi_i = data_x_posi_i[x_min:x_max, y_min:y_max, z_min:z_max]
    m = data_x_posi_i.mean()
    u = data_x_posi_i.std()
    if u != 0:
        data_x_posi_i = (data_x_posi_i - m) / u
    min_value = data_x_posi_i.min()
    data_x_posi_i = conv_ConstantPad3d(data_x_posi_i, min_value)
    data_x_posi_i = torch.unsqueeze(data_x_posi_i, 0)
    data_x_posi_i = torch.unsqueeze(data_x_posi_i, 0)
    data_x_posi_i = data_x_posi_i.to(device)

    density_feature = model(data_x_posi_i)
    density_feature = torch.squeeze(density_feature, 0)
    density_feature = torch.squeeze(density_feature, 0)
    density_feature = torch.squeeze(density_feature, 0)
    density_feature = torch.squeeze(density_feature, 0)

    return list(density_feature.cpu().numpy())

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model = SCUNet(
        in_nc=1,
        config=[2,2,2,2,2,2,2,2,2],
        dim=64,
        drop_path_rate=0.3,
        input_resolution=48,
        head_dim=16,
        window_size=3,
    )
model = model.to(device)
data_dir_density = sys.argv[1] + '/'
input_map = sys.argv[2]
dir = '../../ckpt/DensityTower.pth'
checkpoint = torch.load(dir, map_location=device)
model.load_state_dict(checkpoint['net'])

density_embedding = []
embedding_density_i = inference(model, data_dir_density + input_map, device)
density_embedding.append(embedding_density_i)

per_file = input_map.split('.')[0] + '_'
density_embedding_file = open("../../results/" + per_file + "densityembedding.txt", "wb")
pickle.dump(density_embedding, density_embedding_file)
density_embedding_file.close()
