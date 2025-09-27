# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
"""
Train and eval functions used in main.py with SADT support
"""
import math
import sys
from typing import Iterable, Optional

import torch

from timm.data import Mixup
from timm.utils import accuracy, ModelEma

from losses import DistillationLoss
import utils

# Import SADT components
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from sadt_training import add_noise_to_weights, restore_weights, add_grads


def train_one_epoch(lr_scheduler, model: torch.nn.Module, criterion: DistillationLoss,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,                    
                    model_ema: Optional[ModelEma] = None, mixup_fn: Optional[Mixup] = None,                    
                    set_training_mode=True, use_sadt=False, sadt_config=None):
    """
    Enhanced training function with SADT support.
    
    Args:
        use_sadt: Enable SADT training
        sadt_config: Dictionary with SADT configuration:
            - noise_std: Standard deviation for weight noise
            - aux_weight: Weight for auxiliary loss  
            - temperature: Temperature for knowledge distillation
    """
    model.train(set_training_mode)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    
    # Add SADT-specific metrics
    if use_sadt:
        metric_logger.add_meter('primary_loss', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
        metric_logger.add_meter('auxiliary_loss', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
        
        # Default SADT configuration
        if sadt_config is None:
            sadt_config = {
                'noise_std': 1e-4,
                'aux_weight': 0.5,
                'temperature': 4.0
            }
        
        kl_criterion = torch.nn.KLDivLoss(reduction='batchmean')
        
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10
    
    num_steps = len(data_loader)
    idx = 0

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        if use_sadt:
            # === SADT Training Step ===
            optimizer.zero_grad()
            
            # 1. Primary forward pass (clean model)
            with torch.cuda.amp.autocast():
                clean_outputs = model(samples)
                primary_loss = criterion(samples, clean_outputs, targets)
            
            # Compute primary gradients
            primary_grads = torch.autograd.grad(
                primary_loss, 
                model.parameters(), 
                retain_graph=True, 
                create_graph=True
            )
            
            # 2. Add noise to weights and get noisy predictions
            original_weights = add_noise_to_weights(model, sadt_config['noise_std'])
            
            with torch.cuda.amp.autocast():
                noisy_outputs = model(samples)
            
            # 3. Restore original weights
            restore_weights(model, original_weights)
            
            # 4. Compute auxiliary loss (consistency)
            clean_probs = torch.log_softmax(clean_outputs / sadt_config['temperature'], dim=1)
            noisy_probs = torch.softmax(noisy_outputs / sadt_config['temperature'], dim=1)
            auxiliary_loss = kl_criterion(clean_probs, noisy_probs) * (sadt_config['temperature'] ** 2)
            
            # 5. Compute auxiliary gradients
            auxiliary_grads = torch.autograd.grad(
                auxiliary_loss,
                model.parameters(),
                retain_graph=False,
                create_graph=False
            )
            
            # 6. Combine gradients
            combined_grads = add_grads(primary_grads, auxiliary_grads, sadt_config['aux_weight'])
            
            # 7. Apply combined gradients
            for param, grad in zip(model.parameters(), combined_grads):
                if param.grad is None:
                    param.grad = grad.clone()
                else:
                    param.grad.data.copy_(grad)
            
            # 8. Optimizer step
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss_scaler(primary_loss + sadt_config['aux_weight'] * auxiliary_loss, 
                       optimizer, clip_grad=max_norm,
                       parameters=model.parameters(), create_graph=is_second_order,
                       update_grad=False)  # Don't update gradients, we already set them
            
            # Update metrics
            metric_logger.update(loss=(primary_loss + sadt_config['aux_weight'] * auxiliary_loss).item())
            metric_logger.update(primary_loss=primary_loss.item())
            metric_logger.update(auxiliary_loss=auxiliary_loss.item())
            
        else:
            # === Standard Training Step ===
            with torch.cuda.amp.autocast():
                outputs = model(samples)
                loss = criterion(samples, outputs, targets)

            loss_value = loss.item()

            if not math.isfinite(loss_value):
                print("Loss is {}, stopping training".format(loss_value))
                sys.exit(1)

            optimizer.zero_grad()

            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss_scaler(loss, optimizer, clip_grad=max_norm,
                        parameters=model.parameters(), create_graph=is_second_order)

            metric_logger.update(loss=loss_value)
        
        torch.cuda.synchronize()
        if model_ema is not None:
            model_ema.update(model)

        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
    
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def train_one_epoch_sadt_simple(lr_scheduler, model: torch.nn.Module, criterion: DistillationLoss,
                               data_loader: Iterable, optimizer: torch.optim.Optimizer,
                               device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,                    
                               model_ema: Optional[ModelEma] = None, mixup_fn: Optional[Mixup] = None,                    
                               set_training_mode=True, sadt_trainer=None):
    """
    Simplified SADT training function using SADTTrainer class.
    """
    model.train(set_training_mode)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    
    if sadt_trainer:
        metric_logger.add_meter('primary_loss', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
        metric_logger.add_meter('auxiliary_loss', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        if sadt_trainer:
            # Use SADT trainer
            primary_loss, auxiliary_loss, total_loss = sadt_trainer.sadt_step(samples, targets)
            
            metric_logger.update(loss=total_loss)
            metric_logger.update(primary_loss=primary_loss)
            metric_logger.update(auxiliary_loss=auxiliary_loss)
        else:
            # Standard training
            with torch.cuda.amp.autocast():
                outputs = model(samples)
                loss = criterion(samples, outputs, targets)

            loss_value = loss.item()

            if not math.isfinite(loss_value):
                print("Loss is {}, stopping training".format(loss_value))
                sys.exit(1)

            optimizer.zero_grad()
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss_scaler(loss, optimizer, clip_grad=max_norm,
                        parameters=model.parameters(), create_graph=is_second_order)
            
            metric_logger.update(loss=loss_value)
        
        torch.cuda.synchronize()
        if model_ema is not None:
            model_ema.update(model)

        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
    
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader, model, device):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    # switch to evaluation mode
    model.eval()

    for images, target in metric_logger.log_every(data_loader, 10, header):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        # compute output
        with torch.cuda.amp.autocast():
            output = model(images)
            loss = criterion(output, target)

        acc1, acc5 = accuracy(output, target, topk=(1, 5))

        batch_size = images.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()} 
