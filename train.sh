#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES=0

python train_smile.py \
    --dataset_name 'cub' \
    --batch_size 128 \
    --grad_from_block 11 \
    --epochs 100 \
    --base_model vit_dino \
    --num_workers 3 \
    --use_ssb_splits 'False' \
    --sup_con_weight 0.5 \
    --weight_decay 5e-5 \
    --contrast_unlabel_only 'False' \
    --transform 'imagenet' \
    --lr 0.01 \
    --eval_funcs 'v1' 'v2' \
    --n_protos 10 \
    --lambda_pcon 1.0 \
    --proto_m 0.999 \
    --k 5 \
    --cache_size 6
