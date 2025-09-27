#!/bin/bash

# Multi-GPU RMT Training with SADT
# This script launches distributed training across 4 RTX 4090 GPUs

# Set the data path (CHANGE THIS TO YOUR DATASET PATH)
DATA_PATH="/2tb/Farid_image_classification/ILSVRC2017_CLS-LOC/ILSVRC/Data/CLS-LOC"
OUTPUT_DIR="./multigpu_sadt_results"

# Training configuration
MODEL="RMT_T"
BATCH_SIZE=32  # Reduced per GPU batch size for SADT memory requirements
EPOCHS=300
LR=5e-4

# SADT configuration
USE_SADT="--use-sadt"
SADT_NOISE_STD=1e-4
SADT_AUX_WEIGHT=0.5
SADT_TEMPERATURE=4.0

# GPU configuration
GPUS="0,1,2,3"  # Use all 4 GPUs
MASTER_PORT=12355

echo "🚀 Starting Multi-GPU RMT Training with SADT"
echo "📊 Model: $MODEL"
echo "🔥 GPUs: $GPUS"
echo "📁 Data: $DATA_PATH"
echo "💾 Output: $OUTPUT_DIR"
echo "🎯 SADT: Enabled"
echo "----------------------------------------"

# Launch distributed training with conda python
$CONDA_PREFIX/bin/python -m torch.distributed.run \
    --nproc_per_node=4 \
    --master_port=$MASTER_PORT \
    main_sadt.py \
    --model $MODEL \
    --data-path $DATA_PATH \
    --data-set IMNET \
    --batch-size $BATCH_SIZE \
    --epochs $EPOCHS \
    --lr $LR \
    --output_dir $OUTPUT_DIR \
    $USE_SADT \
    --sadt-noise-std $SADT_NOISE_STD \
    --sadt-aux-weight $SADT_AUX_WEIGHT \
    --sadt-temperature $SADT_TEMPERATURE \
    --weight-decay 0.05 \
    --drop-path 0.1 \
    --mixup 0.8 \
    --cutmix 1.0 \
    --world_size 4 \
    --gradient-accumulation-steps 2 \
    --num_workers 8

echo "✅ Training completed!" 
