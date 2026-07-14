#!/usr/bin/env python
#-*- coding:utf-8 -*-


import shutil, os, sys, time, random, pickle, io, gzip
import re, json, platform, tempfile, importlib, pathlib 
import argparse, multiprocessing, subprocess, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from copy import deepcopy
import hashlib
from multiprocessing import Pool
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import time
import zlib

from cryofold.libs.structure.protein_chain import ProteinChain
from cryofold.libs.structure.protein_complex import ProteinComplex
from cryofold.utils.cn.chain_comparison import chain_comparison
from cryofold import config as cfg


NCPU = 10

def is_two_pdb_overlap(pdbfile1, pdbfile2, found_value=0.5, mode='both') -> bool:
    """
    Measure overlap between two PDB files.

    Parameters
    --------------
    pdbfile1: str
    pdbfile2: str
    found_value: Cutoff Found value to define overlap
    mode: left, right, both.

    Return
    --------------
    overlaped: bool
    """
    assert mode in ('left', 'right', 'both')
    met_inter1 = chain_comparison(pdbfile1, pdbfile2, return_results=True)
    met_inter2 = chain_comparison(pdbfile2, pdbfile1, return_results=True)

    if mode == 'left':
        overlaped = (met_inter1['found'] >= found_value)
    elif mode == 'right':
        overlaped = (met_inter2['found'] >= found_value)
    else:
        overlaped = (met_inter1['found'] >= found_value) or (met_inter2['found'] >= found_value)
    # print("found: ", met_inter1['found'])
    return overlaped

def is_overlap(dok_file, domain_paths, found_value=0.3, disable_mp=False):
    """
    Compare dok_file with each PDB file in domain_paths.
    """
    if domain_paths is None or len(domain_paths)==0:
        return False, []

    result_list = []
    overlapped_paths = []
    
    if disable_mp:
        for dpath in domain_paths:
            overlaped = is_two_pdb_overlap(dok_file, dpath, found_value)
            result_list.append(overlaped)
            if overlaped:
                overlapped_paths.append(dpath)
    else:
        # print(f"{NCPU} process to check overlap.")
        with Pool( min(NCPU, os.cpu_count()) ) as pool:
            h_list = []
            for dpath in domain_paths:
                h = pool.apply_async(is_two_pdb_overlap, (dok_file, dpath, found_value))
                h_list.append([h, dpath])
            for h, dpath in h_list:
                overlaped = h.get()
                result_list.append(overlaped)
                if overlaped:
                    overlapped_paths.append(dpath)

    return any(result_list), overlapped_paths


if __name__ == "__main__":
    # pdbpath = "/
    # ddir = "/data1/jobs/230408_000903_11_0f4536f470b2ff1bc4d017192aa09a2b_3/regions/10"
    # pdbpath = f"{ddir}/templ/7y5e_m1:0-177.pdb"
    # bb_pdb_path = f"{ddir}/10_pd_tr_ca.pdb"
    # mappath = f"{ddir}/10.mrc"
    # outpath = f"{ddir}/templ/7y5e_m1:0-177_dtest.pdb"
    # outpath = f"{ddir}/templ/7y5e_m1:0-177_dtest_local.pdb"
    # resolution = 3.3

    # outs = do_refinement(pdbpath, mappath, bb_pdb_path=None, resolution=resolution, stage='v0')
    # print(outs)

    ddir = "/home/zhangqflab/usr/ADPEM_v2.1_Linux_20180228/adpem_test/"
    pdbpath = f"{ddir}/chainA/adpEM0003.pdb"
    # pdbpath = f"{ddir}/chainA/2c7e_A.pdb"
    # bb_pdb_path = f"{ddir}/10_pd_tr_ca.pdb"
    mappath = f"{ddir}/emd1047.mrc"
    outpath = f"{ddir}/chainA/adpEM0003_local.pdb"
    resolution = 14.9

    # outs = do_refinement(pdbpath, mappath, outpath, resolution=resolution, stage='v0', islocal=True)
    outs = do_refinement(pdbpath, mappath, outpath, resolution=resolution, stage='v0', islocal=False, n=10, corr_thr=0.05)
    print(outs)

    