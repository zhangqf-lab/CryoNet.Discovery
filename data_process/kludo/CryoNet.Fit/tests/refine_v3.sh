#!/bin/bash


re=4.5
no=1
in=tests/data/map.mrc
o0=tests/data/map_cf.pdb
o1=tests/data/map_cf_fit.pdb
CUDA_VISIBLE_DEVICES=3 python tests/refine_v.py $in $o0 $o1 $re $no


