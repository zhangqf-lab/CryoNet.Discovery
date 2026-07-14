import os
import numpy as np
import time
import faiss
import pickle
import argparse

parser = argparse.ArgumentParser(description='database')
parser.add_argument('--database', help='database')
parser.add_argument('--nlist', default=-1, help='all group num')
parser.add_argument('--nprobe', default=-1, help='search group num')
parser.add_argument('--searchnumstructure', default=-1, help='search structure num')
parser.add_argument('--input', help='input density map')
args = parser.parse_args()

if args.database.lower() == 'cath_benchmark' or args.database == 'CATH_benchmark':
    per_file_model = "cath_benchmark"
    information_file = '../../data_list/cath_DateDB_bench.txt'
elif args.database.lower() == 'cath':
    per_file_model = "cath"
    information_file = '../../data_list/cath_DateDB_full.txt'
elif args.database.lower() == 'scope_benchmark':
    per_file_model = "scope_benchmark"
    information_file = '../../data_list/scope_DateDB_bench.txt'
else:
    per_file_model = "scope"
    information_file = '../../data_list/scope_DateDB_full.txt'

dir_pdb_read = open(information_file, 'r')
dir_pdb_list = dir_pdb_read.read().splitlines()
dir_pdb_read.close()
dir_searched_target_detail = {}
for dir_pdb_i in dir_pdb_list:
    dir_pdb_i_list = dir_pdb_i.split()
    key_i = dir_pdb_i_list[1]
    dir_searched_target_detail[key_i] = dir_pdb_i_list[-1]

train_modelembedding_file = open(f"../../ckpt/{per_file_model}/{per_file_model}_DateDB_list_modelembedding.txt", "rb")
train_modelembedding = pickle.load(train_modelembedding_file)

train_modelid_file = open(f"../../ckpt/{per_file_model}/{per_file_model}_DateDB_list_modelid.txt", "rb")
train_modelid = pickle.load(train_modelid_file)

train_modellabel_file = open(f"../../ckpt/{per_file_model}/{per_file_model}_DateDB_list_modellabel.txt", "rb")
train_modellabel = pickle.load(train_modellabel_file)

all_dic_modelid_label_file = open(f"../../ckpt/{per_file_model}/{per_file_model}_DateDB_dic_modelid_label.txt", "rb")
all_dic_modelid_label = pickle.load(all_dic_modelid_label_file)

per_file = args.input.split('.')[0] + '_'
density_embedding_file = open("../../results/" + per_file + "densityembedding.txt", "rb")
density_embedding = pickle.load(density_embedding_file)
os.remove("../../results/" + per_file + "densityembedding.txt")

def search_func(k, xq, index):
    D, I = index.search(xq, k)
    return I[-k:].flatten()


xb = np.array(train_modelembedding)
start = time.time()
nlist = len(train_modelembedding)
d = 128
quantizer = faiss.IndexFlatIP(d)
index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)
index.train(xb)
index.add(xb)
end = time.time()
index.nprobe = nlist

searchnumstructure = int(len(train_modelembedding))
train_embedding_i = np.expand_dims(np.array(density_embedding[0]), axis=0)
index_search = search_func(searchnumstructure, train_embedding_i, index)
structure_id_search = []
label_search_list = []
mse_list = []
detail_infor = []
rank_list = []
rank_i = 0
domain_uniq = []
domain_structure_dir = {}
for j in index_search:
    rank_i = rank_i + 1
    label_search = all_dic_modelid_label[train_modelid[j]]
    if train_modelid[j] in dir_searched_target_detail:
        detail_infor.append(dir_searched_target_detail[train_modelid[j]])

    label_search_list.append(label_search)
    structure_id_search.append(train_modelid[j])
    rank_list.append(rank_i)
    if label_search in domain_uniq:
        domain_structure_dir_i = domain_structure_dir[label_search]
        domain_structure_dir[label_search] = domain_structure_dir_i + ',' + train_modelid[j]
    else:
        domain_uniq.append(label_search)
        domain_structure_dir[label_search] = train_modelid[j]

from collections import OrderedDict
label_search_list_small = list(OrderedDict.fromkeys(label_search_list))

import pandas as pd

data = {'Rank': rank_list,
        'Structrue ID': structure_id_search,
        'Domain ID': label_search_list,
        'Detail information': detail_infor,
       }

df = pd.DataFrame(data)
df.to_csv("../../results/" + per_file + 'result.tsv', sep='\t', index=False)
print("Result 1 at : ../../results/" + per_file + 'result.tsv')
rank_uniq = []
for i in range(0, len(domain_uniq)):
    rank_uniq.append(i+1)


domain_structure_list = []
for i in domain_uniq:
    domain_structure_list.append(domain_structure_dir[i])
data_uniq = {'Rank': rank_uniq,
        'Structrue IDs': domain_structure_list,
        'Domain ID': domain_uniq,
       }
df_uniq = pd.DataFrame(data_uniq)
df_uniq.to_csv("../../results/" + per_file + 'result_uniq.tsv', sep='\t', index=False)
print("Result 2 at : ../../results/" + per_file + 'result_uniq.tsv')
