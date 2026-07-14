from config_add_metrics import model_config
import numpy as np
from np import residue_constants
from np import protein as protein
import os
import warnings
warnings.filterwarnings('ignore')
import copy
from typing import Mapping, Tuple, List, Optional, Dict, Sequence
import ml_collections
import torch
from data import data_transforms
from model.model import TwoTower as TwoTower_modelpart
from data import mmcif_parsing
import pickle
FeatureDict = Mapping[str, np.ndarray]
TensorDict = Dict[str, torch.Tensor]


def nonensembled_transform_fns(common_cfg, mode_cfg):
    transforms = [
        data_transforms.cast_to_64bit_ints,
        data_transforms.squeeze_features,
        data_transforms.make_seq_mask,
    ]
    if common_cfg.use_templates:
        transforms.extend(
            [
                data_transforms.fix_templates_aatype,
                data_transforms.make_template_mask,
                data_transforms.make_pseudo_beta("template_"),
            ]
        )
        if common_cfg.use_template_torsion_angles:
            transforms.extend(
                [
                    data_transforms.atom37_to_torsion_angles("template_"),
                ]
            )

    transforms.extend(
        [
            data_transforms.make_atom14_masks,
        ]
    )

    if mode_cfg.supervised:
        transforms.extend(
            [
                data_transforms.make_atom14_positions,
                data_transforms.atom37_to_frames,
                data_transforms.atom37_to_torsion_angles(""),
                data_transforms.make_pseudo_beta(""),
                data_transforms.get_backbone_frames,
                data_transforms.get_chi_angles,
            ]
        )

    return transforms

def process_tensors_from_config(tensors, common_cfg, mode_cfg):

    nonensembled = nonensembled_transform_fns(
        common_cfg,
        mode_cfg,
    )

    tensors = compose(nonensembled)(tensors)

    return tensors


@data_transforms.curry1
def compose(x, fs):
    for f in fs:
        x = f(x)
    return x


def np_to_tensor_dict(
    np_example: Mapping[str, np.ndarray],
    features: Sequence[str],
) -> TensorDict:
    tensor_dict = {
        k: torch.tensor(v) for k, v in np_example.items() if k in features
    }

    return tensor_dict


def make_data_config(
    config: ml_collections.ConfigDict,
    mode: str,
    num_res: int,
) -> Tuple[ml_collections.ConfigDict, List[str]]:
    cfg = copy.deepcopy(config)
    mode_cfg = cfg.data[mode]
    with cfg.unlocked():
        if mode_cfg.crop_size is None:
            mode_cfg.crop_size = num_res

    feature_names = cfg.data.common.unsupervised_features

    if cfg.data[mode].supervised:
        feature_names += cfg.data.supervised.supervised_features

    return cfg, feature_names


def np_example_to_features(
    np_example: FeatureDict,
    config: ml_collections.ConfigDict,
    mode: str,
):
    np_example = dict(np_example)
    num_res = int(np_example["seq_length"][0])
    cfg, feature_names = make_data_config(config, mode=mode, num_res=num_res)

    if "deletion_matrix_int" in np_example:
        np_example["deletion_matrix"] = np_example.pop(
            "deletion_matrix_int"
        ).astype(np.float32)

    tensor_dict = np_to_tensor_dict(
        np_example=np_example, features=feature_names
    )
    with torch.no_grad():
        features = process_tensors_from_config(
            tensor_dict,
            cfg.data.common,
            cfg.data[mode],
        )

    if mode == "train":
        p = torch.rand(1).item()
        use_clamped_fape_value = float(p < cfg.data.supervised.clamp_prob)
        features["use_clamped_fape"] = torch.full(
            size=[cfg.data.common.max_recycling_iters + 1],
            fill_value=use_clamped_fape_value,
            dtype=torch.float32,
        )
    else:
        features["use_clamped_fape"] = torch.full(
            size=[cfg.data.common.max_recycling_iters + 1],
            fill_value=0.0,
            dtype=torch.float32,
        )

    return {k: v for k, v in features.items()}

class FeaturePipeline:
    def __init__(
        self,
        config: ml_collections.ConfigDict,
    ):
        self.config = config

    def process_features(
        self,
        raw_features: FeatureDict,
        mode: str = "train", 
    ) -> FeatureDict:
        return np_example_to_features(
            np_example=raw_features,
            config=self.config,
            mode=mode,
        )


def make_sequence_features(
    sequence: str, description: str, num_res: int
) -> FeatureDict:
    features = {}
    features["aatype"] = residue_constants.sequence_to_onehot(
        sequence=sequence,
        mapping=residue_constants.restype_order_with_x,
        map_unknown_to_x=True,
    )
    features["between_segment_residues"] = np.zeros((num_res,), dtype=np.int32)
    features["domain_name"] = np.array(
        [description.encode("utf-8")], dtype=np.object_
    )
    features["residue_index"] = np.array(range(num_res), dtype=np.int32)
    features["seq_length"] = np.array([num_res] * num_res, dtype=np.int32)
    features["sequence"] = np.array(
        [sequence.encode("utf-8")], dtype=np.object_
    )
    return features

def _aatype_to_str_sequence(aatype):
    return ''.join([
        residue_constants.restypes_with_x[aatype[i]] 
        for i in range(len(aatype))
    ])
def make_protein_features(
    protein_object: protein.Protein, 
    description: str,
    _is_distillation: bool = False,
) -> FeatureDict:
    pdb_feats = {}
    aatype = protein_object.aatype
    sequence = _aatype_to_str_sequence(aatype)
    pdb_feats.update(
        make_sequence_features(
            sequence=sequence,
            description=description,
            num_res=len(protein_object.aatype),
        )
    )

    all_atom_positions = protein_object.atom_positions
    all_atom_mask = protein_object.atom_mask

    pdb_feats["all_atom_positions"] = all_atom_positions.astype(np.float32)
    pdb_feats["all_atom_mask"] = all_atom_mask.astype(np.float32)

    pdb_feats["resolution"] = np.array([0.]).astype(np.float32)
    pdb_feats["is_distillation"] = np.array(
        1. if _is_distillation else 0.
    ).astype(np.float32)

    return pdb_feats


def make_pdb_features(
    protein_object: protein.Protein,
    description: str,
    is_distillation: bool = True,
    confidence_threshold: float = 50.,
) -> FeatureDict:
    pdb_feats = make_protein_features(
        protein_object, description, _is_distillation=True
    )

    if(is_distillation):
        high_confidence = protein_object.b_factors > confidence_threshold
        high_confidence = np.any(high_confidence, axis=-1)
        pdb_feats["all_atom_mask"] *= high_confidence[..., None]

    return pdb_feats

def make_mmcif_features(
    mmcif_object: mmcif_parsing.MmcifObject, chain_id: str
) -> FeatureDict:
    input_sequence = mmcif_object.chain_to_seqres[chain_id]
    description = "_".join([mmcif_object.file_id, chain_id])
    num_res = len(input_sequence)

    mmcif_feats = {}

    mmcif_feats.update(
        make_sequence_features(
            sequence=input_sequence,
            description=description,
            num_res=num_res,
        )
    )

    all_atom_positions, all_atom_mask = mmcif_parsing.get_atom_coords(
        mmcif_object=mmcif_object, chain_id=chain_id
    )
    mmcif_feats["all_atom_positions"] = all_atom_positions
    mmcif_feats["all_atom_mask"] = all_atom_mask

    mmcif_feats["resolution"] = np.array(
        [mmcif_object.header["resolution"]], dtype=np.float32
    )

    mmcif_feats["release_date"] = np.array(
        [mmcif_object.header["release_date"].encode("utf-8")], dtype=np.object_
    )

    mmcif_feats["is_distillation"] = np.array(0., dtype=np.float32)

    return mmcif_feats

def process_mmcif(
        mmcif: mmcif_parsing.MmcifObject,
        chain_id: Optional[str] = None,
    ) -> FeatureDict:
        if chain_id is None:
            chains = mmcif.structure.get_chains()
            chain = next(chains, None)
            if chain is None:
                raise ValueError("No chains in mmCIF file")
            chain_id = chain.id

        mmcif_feats = make_mmcif_features(mmcif, chain_id)


        return {**mmcif_feats}

def _parse_mmcif(path, file_id, chain_id):
        with open(path, 'r') as f:
            mmcif_string = f.read()

        mmcif_object = mmcif_parsing.parse(
            file_id=file_id, mmcif_string=mmcif_string
        )

        if(mmcif_object.mmcif_object is None):
            raise list(mmcif_object.errors.values())[0]

        mmcif_object = mmcif_object.mmcif_object

        data = process_mmcif(
            mmcif=mmcif_object,
            chain_id=chain_id
        )

        return data

def process_pdb(
    pdb_path: str,
    is_distillation: bool = True,
    chain_id: Optional[str] = None,
    _structure_index: Optional[str] = None,
) -> FeatureDict:
    if(_structure_index is not None):
        db_dir = os.path.dirname(pdb_path)
        db = _structure_index["db"]
        db_path = os.path.join(db_dir, db)
        fp = open(db_path, "rb")
        _, offset, length = _structure_index["files"][0]
        fp.seek(offset)
        pdb_str = fp.read(length).decode("utf-8")
        fp.close()
    else:
        with open(pdb_path, 'r') as f:
            pdb_str = f.read()

    protein_object = protein.from_pdb_string(pdb_str, chain_id) 
    description = os.path.splitext(os.path.basename(pdb_path))[0].upper()
    pdb_feats = make_pdb_features(
        protein_object, 
        description, 
        is_distillation=is_distillation
    )

    return {**pdb_feats}

def get_feat(dir_now, model_name, mode, config):
    spl = model_name.split('_')
    if(len(spl) == 3):
        file_id, chain_id, domain_num = spl
    else:
        file_id, = spl
        chain_id = None
    ext = ".pdb"
    file_id = model_name  + ext
    path = os.path.join(dir_now, file_id)
    if(ext == ".cif"):
        data = _parse_mmcif(
            path, file_id, chain_id,
        )
    elif(ext == ".pdb"):
        structure_index = None
        data = process_pdb(
            pdb_path=path,
            is_distillation=treat_pdb_as_distillation,
            chain_id=chain_id,
            _structure_index=structure_index,
        )

    feature_pipeline = FeaturePipeline(config) 
    feats = feature_pipeline.process_features(data, mode)
    return feats

@torch.no_grad()
def inference(model, dir_now, model_name, mode, config, tbatch_num, ite_num, device):
    model.eval()
    
    feats = get_feat(dir_now, model_name, mode, config)
    for i in feats:
        feats[i] = feats[i].to(device)
        
    feats_inference = []
    feats_inference.append(feats)
    
    key_names = feats_inference[0].keys()
    ignore_keys = ['seq_length','resolution','is_distillation','use_clamped_fape']
    feats_list = {}
    
    for k in key_names:
        if k in ignore_keys:
            continue
        feats_list_i = []
        mask_list_i = []
        for i in range(len(feats_inference)):
            batch = feats_inference[i][k]
            batch_pad = batch
            if feats_list_i == []:
                feats_list_i = batch_pad.unsqueeze(0)
            else:
                feats_list_i = torch.cat((feats_list_i, batch_pad.unsqueeze(0)),dim=0)
        feats_list[k] = feats_list_i.to(device)
    
    model_feature = model(feats_list)
    model_feature = torch.squeeze(model_feature, 0)
    model_feature = torch.squeeze(model_feature, 0)
    model_feature = torch.squeeze(model_feature, 0)
    print('Test: [{}/{}]'.format(ite_num+1, tbatch_num))
    
    return list(model_feature.cpu().numpy())

def batch_generator(all_data, batch_size, shuffle=False):
    all_data = [np.array(d) for d in all_data]
    data_size = all_data[0].shape[0]
    print("data_size: ", data_size)
    if shuffle:
        p = np.random.permutation(data_size)
        all_data = [d[p] for d in all_data]

    batch_count = 0
    while True:
        if batch_count * batch_size + batch_size > data_size:
            print("again")
            batch_count = 0
            if shuffle:
                p = np.random.permutation(data_size)
                all_data = [d[p] for d in all_data]
        start = batch_count * batch_size
        end = start + batch_size
        batch_count += 1
        yield [d[start: end] for d in all_data]

config = model_config() 
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
model = TwoTower_modelpart(config)
model = model.to(device)
treat_pdb_as_distillation = False
dataFile = "../../data_list/cath_information_one.txt"
print(dataFile)
file_data = open(dataFile, 'r')
x = file_data.read().splitlines()
file_data.close()
dir_now = '../../data/pdb/pdb_domain/'
test_num = len(x)
        
dir_ckpt = "../../ckpt/AtomTower.pth"
checkpoint = torch.load(dir_ckpt, map_location=device)
model.load_state_dict(checkpoint['net'])
    
batch_gen = batch_generator([x, x], 1, shuffle=True)

all_dic_modelid_embedding = {}
all_dic_modelid_label = {}
all_modelid = []
all_modellabel = []
all_modelembedding = []
    
for ite_num in range(0, test_num):
    batch_x, batch_y = next(batch_gen)
    model_name = batch_x[0].split()[1]
    model_label = batch_x[0].split()[2]

    try:
        mode = "eval"
            
        if model_name in all_dic_modelid_embedding.keys():
            print("already have")
            continue

        model_embedding_i = inference(model, dir_now, model_name, mode, config, test_num, ite_num, device)
        all_dic_modelid_embedding[model_name] = model_embedding_i
        all_dic_modelid_label[model_name] = model_label
        all_modelid.append(model_name)
        all_modellabel.append(model_label)
        all_modelembedding.append(model_embedding_i)
            
    except Exception as exception:
        print(exception)
        continue
    else:
        print("success!!!")
    
    per_file = "test"

    os.makedirs(f"../../ckpt/{per_file}", exist_ok=True)
    
    all_dic_modelid_embedding_file = open(f"../../ckpt/{per_file}/{per_file}_DateDB_dic_modelid_embedding.txt", "wb")
    pickle.dump(all_dic_modelid_embedding, all_dic_modelid_embedding_file)  
    all_dic_modelid_embedding_file.close()
    
    all_dic_modelid_label_file = open(f"../../ckpt/{per_file}/{per_file}_DateDB_dic_modelid_label.txt", "wb")
    pickle.dump(all_dic_modelid_label, all_dic_modelid_label_file)  
    all_dic_modelid_label_file.close()
    
    all_modelid_file = open(f"../../ckpt/{per_file}/{per_file}_DateDB_list_modelid.txt", "wb")
    pickle.dump(all_modelid, all_modelid_file)  
    all_modelid_file.close()
    
    all_modellabel_file = open(f"../../ckpt/{per_file}/{per_file}_DateDB_list_modellabel.txt", "wb")
    pickle.dump(all_modellabel, all_modellabel_file)  
    all_modellabel_file.close()
    
    all_modelembedding_file = open(f"../../ckpt/{per_file}/{per_file}_DateDB_list_modelembedding.txt", "wb")
    pickle.dump(all_modelembedding, all_modelembedding_file)  
    all_modelembedding_file.close()
