#!/bin/bash


re=4.5
no=1
in=$1
o0=$2
o1=$3
python tests/refine_v.py $in $o0 $o1 $re $no


