
from pathlib import Path
import os,time,gc
from tracemalloc import start
pkg_dir = os.path.abspath(str(Path(__file__).parent.parent))
import sys
sys.path.insert(0, pkg_dir)

import torch
from cryonet.libs.density.fitter  import Fitter
from cryonet.libs.structure.protein_complex import ProteinComplex, protein_chain_list_to_protein_complex


if __name__ == '__main__':
    map_path = sys.argv[1]
    ca_path  = sys.argv[2]
    out_path = sys.argv[3]
    resoluti = float(sys.argv[4])
    n   = int( sys.argv[5])
    if len(sys.argv)>6:
        den_thr = float(sys.argv[6])
    else:
        den_thr = None
    start_time = time.time()
    # resolution = 6
    # den_thr = 0.182
    # den_thr = None
    bw =8
    voxel_size=2
    ang_interval=15
    num_workers=8

    pc = ProteinComplex.from_file(ca_path)
    start_time = time.time()
    dd = Fitter(map_path, out_path, pcomplex=pc, res=resoluti, topn=n, t=den_thr, voxel_size=voxel_size, num_workers=num_workers)
    print(f'time of init:{time.time() - start_time}')
    # dd.do()
    dd.do_local()
    # dd.do_batched(batch_size=16, max_workers=4)

    outs = dd.final_list

    outs[0]['pc'].to_pdb(out_path)
    pc_list = []
    # pc_list2 = []
    corr = 0
    i = 0
    # if cfg.DEBUG:breakpoint()
    if len(outs) >=2: 
        for item in outs:
            # for chain in item['pc'].chain_iter():
            #     # chain.chain_id_prev = chain.chain_id
            path=out_path.replace(".pdb",f"{i}_{item['corr']:.2f}.pdb")
            item['pc'].to_pdb(path)
            #     print(path)
            #     corr += item['corr']
            #     i += 1
            #     pc_list.append(chain)
            #     if i==3:
            #         break
            i += 1
        # pcompl = protein_chain_list_to_protein_complex(pc_list)
        # path=out_path.replace(".pdb",f"_0.pdb")
        
        # pcompl = ProteinComplex.from_chains(pc_list)
        # pcompl.to_pdb(path)

    end_time = time.time()-start_time
    # del dd
    # gc.collect()
    # if torch.cuda.is_available():
    #     torch.cuda.empty_cache()




    print(str(int(end_time))+'s')
    #breakpoint()
