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
        end_index = each_part_indexs.split('-')[1][:-2]
        line_each = each_part(lines, int(start_index), int(end_index))
        line_domain = line_domain + line_each
    return line_domain

def chain_each(pdb_id, seq_id, domain_index, domain_infor):
    file_chain = open('../data/pdb/pdb_chain/' + pdb_id + '_' + seq_id + '.pdb', 'r')
    lines = file_chain.read().splitlines()
    line_domain = domain_each(lines, domain_infor)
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
    f=open('../data/pdb/pdb_domain/' + pdb_id + "_" + seq_id + "_" + str(domain_index) + ".pdb",'w')
    f.write(end_str.join(line_domain)) 
    f.close()

dataFile = "../data_list/cath_DateDB.txt"
file_data = open(dataFile, 'r')
x = file_data.read().splitlines()
file_data.close()

for file_seq in x:
    file_str = file_seq.split()
    
    pdb_id = file_str[1].split('_')[0]
    seq_id = file_str[1].split('_')[1]
    domain_index = int(file_str[1].split('_')[2])
    
    io = PDBIO()
    parser = FastMMCIFParser(QUIET = True)
    structure = parser.get_structure(pdb_id, '../data/pdb/pdb_whole/' + pdb_id + '.cif')
    io.set_structure(structure)
    io.save('../data/pdb/pdb_chain/' + pdb_id + '_' + seq_id +'.pdb', ChainSelect(seq_id))
    
    domain_infor = file_str[3]
    print(domain_infor)
    chain_each(pdb_id, seq_id, domain_index, domain_infor)
    
