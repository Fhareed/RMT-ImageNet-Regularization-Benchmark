#!/bin/bash

# Multi-GPU RMT Training with SAM
# This script launches distributed SAM training across 4 RTX 4090 GPUs

# Activate conda environment
source ~/anaconda3/etc/profile.d/conda.sh
conda activate rmt_farid

# Export the conda environment paths
export PATH="$CONDA_PREFIX/bin:$PATH"
export PYTHONPATH="$CONDA_PREFIX/lib/python3.10/site-packages:$PYTHONPATH"

# Fix numpy version first
pip install "numpy<2.0" --quiet

echo "🚀 Starting Multi-GPU RMT Training with SAM"
echo "📊 Model: RMT_T"
echo "🔥 GPUs: 0,1,2,3"
echo "📁 Data: /2tb/Farid_image_classification/ILSVRC2017_CLS-LOC/ILSVRC/Data/CLS-LOC"
echo "💾 Output: ./multigpu_sam_results"
echo "🎯 SAM: Enabled"
echo "----------------------------------------"

# GPU configuration
export CUDA_VISIBLE_DEVICES="0,1,2,3"
GPUS="0,1,2,3"
MASTER_PORT=12358

# Set the data path
DATA_PATH="/2tb/Farid_image_classification/ILSVRC2017_CLS-LOC/ILSVRC/Data/CLS-LOC"
OUTPUT_DIR="./multigpu_sam_results"

# Training configuration
MODEL="RMT_T"
BATCH_SIZE=64  # Per GPU batch size (reduced for memory efficiency)
EPOCHS=300
LR=5e-4

# SAM configuration
USE_SAM="--use-sam"
SAM_RHO=0.05
SAM_ADAPTIVE="--sam-adaptive"

# Create output directory
mkdir -p $OUTPUT_DIR

# Launch distributed training with conda python
$CONDA_PREFIX/bin/python -m torch.distributed.run \
    --nproc_per_node=4 \
    --master_port=$MASTER_PORT \
    main_sam.py \
    --model $MODEL \
    --data-path $DATA_PATH \
    --data-set IMNET \
    --batch-size $BATCH_SIZE \
    --epochs $EPOCHS \
    --lr $LR \
    --output_dir $OUTPUT_DIR \
    $USE_SAM \
    --sam-rho $SAM_RHO \
    $SAM_ADAPTIVE \
    --weight-decay 0.05 \
    --drop-path 0.1 \
    --mixup 0.8 \
    --cutmix 1.0 \
    --world_size 4

echo "✅ Training completed!" 
