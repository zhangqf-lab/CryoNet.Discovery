#!/bin/bash


# re=4.5
# no=1
# in=tests/data/map.mrc
# o0=tests/data/map_cf.pdb
# o1=tests/data/map_cf_fit.pdb

re=1.9
no=1
in=/home/huangfuyao/proj/cryonet.fit/fit_local/emd_7770.map
o0=/home/huangfuyao/proj/cryonet.fit/fit_local/6cvm_rot.cif
o1=/home/huangfuyao/proj/cryonet.fit/fit_local/6cvm_fit_local_debug_new.pdb



CUDA_VISIBLE_DEVICES=0 python /home/huangfuyao/proj/cryonet.fit/tests/refine_local.py $in $o0 $o1 $re $no


