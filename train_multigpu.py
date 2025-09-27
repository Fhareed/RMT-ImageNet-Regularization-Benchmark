#!/usr/bin/env python3
"""
Multi-GPU Training Launcher for RMT with SADT
This script launches distributed training across multiple GPUs
"""

import os
import sys
import subprocess
import argparse
import torch

def get_args_parser():
    parser = argparse.ArgumentParser('Multi-GPU RMT Training Launcher', add_help=False)
    
    # Multi-GPU parameters
    parser.add_argument('--gpus', default='0,1,2,3', type=str,
                        help='GPU IDs to use (comma-separated, e.g., 0,1,2,3)')
    parser.add_argument('--nodes', default=1, type=int,
                        help='Number of nodes for distributed training')
    parser.add_argument('--node-rank', default=0, type=int,
                        help='Node rank for distributed training')
    parser.add_argument('--master-addr', default='localhost', type=str,
                        help='Master address for distributed training')
    parser.add_argument('--master-port', default='12355', type=str,
                        help='Master port for distributed training')
    
    # Model and training parameters
    parser.add_argument('--model', default='RMT_S', choices=['RMT_T', 'RMT_S', 'RMT_B', 'RMT_L'],
                        help='RMT model architecture')
    parser.add_argument('--data-path', required=True, type=str,
                        help='Path to dataset')
    parser.add_argument('--batch-size', default=128, type=int,
                        help='Batch size per GPU')
    parser.add_argument('--epochs', default=300, type=int,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Learning rate')
    parser.add_argument('--output-dir', default='./multigpu_results', type=str,
                        help='Output directory')
    
    # SADT parameters
    parser.add_argument('--use-sadt', action='store_true', default=False,
                        help='Enable SADT training')
    parser.add_argument('--sadt-noise-std', type=float, default=1e-4,
                        help='SADT noise standard deviation')
    parser.add_argument('--sadt-aux-weight', type=float, default=0.5,
                        help='SADT auxiliary loss weight')
    parser.add_argument('--sadt-temperature', type=float, default=4.0,
                        help='SADT temperature')
    
    # Additional training parameters
    parser.add_argument('--weight-decay', type=float, default=0.05,
                        help='Weight decay')
    parser.add_argument('--drop-path', type=float, default=0.1,
                        help='Drop path rate')
    parser.add_argument('--mixup', type=float, default=0.8,
                        help='Mixup alpha')
    parser.add_argument('--cutmix', type=float, default=1.0,
                        help='CutMix alpha')
    
    return parser

def launch_distributed_training(args):
    """Launch distributed training using torch.distributed.launch"""
    
    # Parse GPU IDs
    gpu_ids = [int(x.strip()) for x in args.gpus.split(',')]
    world_size = len(gpu_ids)
    
    print(f"🚀 Launching multi-GPU training on {world_size} GPUs: {gpu_ids}")
    print(f"📊 Model: {args.model}")
    print(f"🎯 SADT: {'Enabled' if args.use_sadt else 'Disabled'}")
    print(f"📁 Data path: {args.data_path}")
    print(f"💾 Output: {args.output_dir}")
    print("-" * 60)
    
    # Set environment variables
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
    
    # Build command
    cmd = [
        sys.executable, '-m', 'torch.distributed.launch',
        '--nproc_per_node', str(world_size),
        '--master_port', args.master_port,
        'main_distributed.py',
        '--model', args.model,
        '--data-path', args.data_path,
        '--batch-size', str(args.batch_size),
        '--epochs', str(args.epochs),
        '--lr', str(args.lr),
        '--weight-decay', str(args.weight_decay),
        '--drop-path', str(args.drop_path),
        '--mixup', str(args.mixup),
        '--cutmix', str(args.cutmix),
        '--output-dir', args.output_dir,
        '--world-size', str(world_size),
        '--dist-url', f'tcp://{args.master_addr}:{args.master_port}'
    ]
    
    # Add SADT parameters if enabled
    if args.use_sadt:
        cmd.extend([
            '--use-sadt',
            '--sadt-noise-std', str(args.sadt_noise_std),
            '--sadt-aux-weight', str(args.sadt_aux_weight),
            '--sadt-temperature', str(args.sadt_temperature)
        ])
    
    print(f"🔧 Command: {' '.join(cmd)}")
    print("-" * 60)
    
    # Launch training
    try:
        subprocess.run(cmd, check=True)
        print("✅ Training completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed with exit code {e.returncode}")
        sys.exit(e.returncode)
    except KeyboardInterrupt:
        print("⚠️ Training interrupted by user")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser('Multi-GPU RMT Training', parents=[get_args_parser()])
    args = parser.parse_args()
    
    # Validate GPU availability
    if not torch.cuda.is_available():
        print("❌ CUDA is not available!")
        sys.exit(1)
    
    gpu_ids = [int(x.strip()) for x in args.gpus.split(',')]
    available_gpus = torch.cuda.device_count()
    
    print(f"🔍 Available GPUs: {available_gpus}")
    print(f"🎯 Requested GPUs: {gpu_ids}")
    
    for gpu_id in gpu_ids:
        if gpu_id >= available_gpus:
            print(f"❌ GPU {gpu_id} not available! Available GPUs: 0-{available_gpus-1}")
            sys.exit(1)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Launch training
    launch_distributed_training(args)

if __name__ == '__main__':
    main() 
