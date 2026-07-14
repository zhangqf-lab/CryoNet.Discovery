import os, re, subprocess, collections, pandas as pd

dataFile = "../data_list/cath_DateDB.txt"
file_data = open(dataFile, 'r')
x = file_data.read().splitlines()
file_data.close()
o = open('chimerax_cut.sh', 'w')
for x_i in x:
    x_list = x_i.split()
    pdb_id = x_list[1].split('_')[0]
    seq_id = x_list[1].split('_')[1]
    domain_index = x_list[1].split('_')[2]
    emdb_id = x_list[4]
    mfile = '../data/emdb/emdb_whole/' + emdb_id + '.map'

    cmd=cmd0 = f'chimerax --nogui --cmd "open {mfile};volume #1 region all step 64;'
    pfile = f'../data/pdb/pdb_domain/' + pdb_id + "_" + seq_id + "_" + domain_index + '.pdb'
    ofile_5ai = '../data/emdb/emdb_domain/' + emdb_id + "_" + seq_id + "_" + domain_index + '.map'
    if os.path.exists(ofile_5ai):
        continue
    cmd += f'open {pfile}; volume zone #1 nearAtoms #2 range 5 newMap true'
    cmd += f' minimalBounds true;save {ofile_5ai} #3; close #2,3;'
    o.write(cmd+'exit;"\n')
    o.flush()
print("success")