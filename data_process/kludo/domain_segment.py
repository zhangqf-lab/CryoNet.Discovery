from Bio.PDB import PDBList, PDBIO, FastMMCIFParser, Select
import os
import subprocess

class ChainSelect(Select):
    def __init__(self, chain):
        self.chain = chain
    def accept_chain(self, chain):
        if chain.get_id() == self.chain:
            return 1
        else:          
            return 0

def each_part(lines, start_index, end_index):
    line_each = []
    for line in lines:
        if line.startswith('END'):
            continue
        if int(line[22:26]) >= start_index and int(line[22:26]) <= end_index:
            line_each.append(line)
    return line_each

def domain_each(lines, indexs):
    line_domain = []
    parts = indexs.split(',')
    for each_part_indexs in parts:
        start_index = each_part_indexs.split('-')[0]
        end_index = each_part_indexs.split('-')[1]
        line_each = each_part(lines, int(start_index), int(end_index))
        line_domain = line_domain + line_each
    return line_domain

def chain_each(pdb_id, seq_id, domain_infor):
    file_chain = open('../../data/pdb/pdb_chain/' + pdb_id + '_' + seq_id + '.pdb', 'r')
    lines = file_chain.read().splitlines()
    domain_indexs = domain_infor.split()
    for index in range(0, int(domain_indexs[2])):
        line_domain = domain_each(lines, domain_indexs[index + 3][1:-1])
        if line_domain[-1].startswith('TER'):
            line_domain.append('END')
        else:
            line_TER = 'TER   '
            line_TER = line_TER + str(int(line_domain[-1][6:11])+1).rjust(5, ' ')
            line_TER = line_TER + '     '
            line_TER = line_TER + ' '
            line_TER = line_TER + line_domain[-1][17:26]
            line_domain.append(line_TER)
            line_domain.append('END')
        end_str = '\n' 
        f=open('../../data/pdb/pdb_domain/' + pdb_id + "_" + seq_id + "_" + str(index) + ".pdb",'w') 
        f.write(end_str.join(line_domain)) 
        f.close()
        
dataFile = "list_of_pdb"
file_data = open(dataFile, 'r')
x = file_data.read().splitlines()
file_data.close()

for file_seq in x:
    pdb_id = file_seq.split('_')[0]
    seq_id = file_seq.split('_')[1]
    try:
        if os.path.exists('../../data/pdb/pdb_chain/' + pdb_id + '_' + seq_id +'.pdb'):
            pass
        else:
            io = PDBIO()
            parser = FastMMCIFParser(QUIET = True)
            structure = parser.get_structure(pdb_id, '../../data/pdb/pdb_whole/' + pdb_id + '.cif')
            io.set_structure(structure)
            io.save('../../data/pdb/pdb_chain/' + pdb_id + '_' + seq_id +'.pdb', ChainSelect(seq_id))

        cmd = 'python3 kludo.py --pdb /data/dmz/pdb_cif/' + pdb_id +'.cif --chainid ' + seq_id + ' --dssppath /home/daimuzhi/miniconda3/envs/kludo/bin/dssp'
        domain_infor = subprocess.getoutput(cmd)
        print(domain_infor)
        chain_each(pdb_id, seq_id, domain_infor)
    except Exception as exception:
        if os.path.exists(pdb_id +'.cif'):
            os.remove(pdb_id +'.cif')
        print(exception)
        continue
    else:
        print("success!!!")
        if os.path.exists(pdb_id +'.cif'):
            os.remove(pdb_id +'.cif')
    
