#!/bin/bash
# Ablation studies on PASCAL-5i (Tables 5-9, Fig. 6). Pass the fold as first argument (default 0).
set -e
cd "$(dirname "$0")/.."
FOLD=${1:-0}
COMMON="--dataset pascal --shot 1 --fold $FOLD --train --test"
B101="$COMMON --backbone resnet101"
B50="$COMMON --backbone resnet50"

# Table 5: with / without sampling inducing points; DGPNet baseline
python main.py $B50 --name abl_sampling_fold$FOLD
python main.py $B50 --no_sampling --name abl_nosampling_fold$FOLD
python main.py $B50 --gp dgp --name abl_dgpnet_fold$FOLD

# Table 6: DKL in weight space (DKL-W), function space (DKL-F) and L_DKL  (ResNet-101)
python main.py $B101 --fix_weight_space --fix_function_space --dkl_weight 0 --name abl_a_fold$FOLD
python main.py $B101 --fix_function_space --dkl_weight 0 --name abl_b_fold$FOLD
python main.py $B101 --fix_weight_space --dkl_weight 0 --name abl_c_fold$FOLD
python main.py $B101 --dkl_weight 0 --name abl_d_fold$FOLD
python main.py $B101 --fix_function_space --name abl_e_fold$FOLD
python main.py $B101 --fix_weight_space --name abl_f_fold$FOLD
python main.py $B101 --name abl_g_fold$FOLD

# Table 7: weight space only / function space only
python main.py $B50 --no_function_space --name abl_weightonly_fold$FOLD
python main.py $B50 --no_weight_space --name abl_funconly_fold$FOLD

# Table 8: single-level GP
python main.py $B50 --levels s16 --name abl_mid_fold$FOLD
python main.py $B50 --levels s32 --name abl_high_fold$FOLD

# Table 9: kernels
python main.py $B50 --kernel linear --name abl_linear_fold$FOLD
python main.py $B50 --kernel laplace --name abl_laplace_fold$FOLD

# Fig. 6: number of RFF bases
for l in 2 4 8 16 32 64 128 256 512 1024; do
  python main.py $B50 --num_bases $l --name abl_bases${l}_fold$FOLD
done
