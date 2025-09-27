import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


def add_noise_to_weights(model: nn.Module, noise_std: float = 1e-4) -> List[torch.Tensor]:
    """
    Add Gaussian noise to model weights (only to multi-dimensional tensors).
    
    Args:
        model: PyTorch model
        noise_std: Standard deviation of Gaussian noise
        
    Returns:
        List of original weights (for restoration)
    """
    original_weights = []
    
    with torch.no_grad():
        for param in model.parameters():
            # Store original weight
            original_weights.append(param.data.clone())
            
            # Add noise only to multi-dimensional tensors (weights, not biases)
            if len(param.shape) > 1:
                noise = torch.randn_like(param) * noise_std
                param.data.add_(noise)
    
    return original_weights


def restore_weights(model: nn.Module, original_weights: List[torch.Tensor]) -> None:
    """
    Restore original weights to the model.
    
    Args:
        model: PyTorch model
        original_weights: List of original weight tensors
    """
    with torch.no_grad():
        for param, orig_weight in zip(model.parameters(), original_weights):
            param.data.copy_(orig_weight)


def add_grads(primary_grads: List[torch.Tensor], 
              auxiliary_grads: List[torch.Tensor], 
              aux_weight: float = 0.5) -> List[torch.Tensor]:
    """
    Combine primary and auxiliary gradients.
    
    Args:
        primary_grads: Gradients from primary loss
        auxiliary_grads: Gradients from auxiliary loss
        aux_weight: Weight for auxiliary gradients
        
    Returns:
        Combined gradients
    """
    combined_grads = []
    
    for primary_grad, aux_grad in zip(primary_grads, auxiliary_grads):
        if primary_grad is not None and aux_grad is not None:
            combined_grad = primary_grad + aux_weight * aux_grad
        elif primary_grad is not None:
            combined_grad = primary_grad
        else:
            combined_grad = aux_grad
        
        combined_grads.append(combined_grad)
    
    return combined_grads


class SADTTrainer:
    """
    Self-Auxiliary Distillation Training (SADT) Trainer for PyTorch models.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 optimizer: torch.optim.Optimizer,
                 primary_criterion: nn.Module,
                 noise_std: float = 1e-4,
                 aux_weight: float = 0.5,
                 temperature: float = 4.0,
                 device: torch.device = torch.device('cuda')):
        """
        Initialize SADT Trainer.
        
        Args:
            model: PyTorch model to train
            optimizer: Optimizer for training
            primary_criterion: Primary loss function (e.g., DistillationLoss)
            noise_std: Standard deviation for weight noise
            aux_weight: Weight for auxiliary loss
            temperature: Temperature for knowledge distillation
            device: Training device
        """
        self.model = model
        self.optimizer = optimizer
        self.primary_criterion = primary_criterion
        self.noise_std = noise_std
        self.aux_weight = aux_weight
        self.temperature = temperature
        self.device = device
        
        # KL divergence for consistency loss
        self.kl_criterion = nn.KLDivLoss(reduction='batchmean')
        
        # Memory optimization flags
        self.clear_cache_frequency = 10  # Clear cache every N steps
    
    def sadt_step(self, 
                  inputs: torch.Tensor, 
                  targets: torch.Tensor) -> Tuple[float, float, float]:
        """
        Memory-optimized SADT training step.
        
        Args:
            inputs: Input batch
            targets: Target labels
            
        Returns:
            Tuple of (primary_loss, auxiliary_loss, total_loss)
        """
        self.model.train()
        
        # Clear any existing gradients
        self.optimizer.zero_grad()
        
        # === Memory-Optimized SADT Implementation ===
        
        # 1. Forward pass with clean model (with gradient computation)
        clean_logits = self.model(inputs)
        
        # IMPORTANT: DistillationLoss expects (inputs, outputs, labels)
        primary_loss = self.primary_criterion(inputs, clean_logits, targets)
        
        # 2. Compute primary gradients and accumulate
        primary_loss.backward(retain_graph=False)
        
        # Store primary gradients
        primary_grads = []
        for param in self.model.parameters():
            if param.grad is not None:
                primary_grads.append(param.grad.clone())
            else:
                primary_grads.append(None)
        
        # Clear gradients for auxiliary step
        self.optimizer.zero_grad()
        
        # 3. Memory-efficient auxiliary step
        with torch.no_grad():
            # Detach clean logits to save memory
            clean_logits_detached = clean_logits.detach()
        
        # 4. Add noise to weights
        original_weights = add_noise_to_weights(self.model, self.noise_std)
        
        # 5. Forward pass with noisy model
        noisy_logits = self.model(inputs)
        
        # 6. Restore original weights immediately
        restore_weights(self.model, original_weights)
        
        # 7. Compute auxiliary loss with detached clean logits
        clean_probs = F.log_softmax(clean_logits_detached / self.temperature, dim=1)
        noisy_probs = F.softmax(noisy_logits / self.temperature, dim=1)
        
        auxiliary_loss = self.kl_criterion(clean_probs, noisy_probs) * (self.temperature ** 2)
        
        # 8. Compute auxiliary gradients
        auxiliary_loss.backward()
        
        # 9. Combine gradients manually
        for param, primary_grad in zip(self.model.parameters(), primary_grads):
            if param.grad is not None and primary_grad is not None:
                # Combine primary and auxiliary gradients
                param.grad.data = primary_grad + self.aux_weight * param.grad.data
            elif primary_grad is not None:
                # Only primary gradient exists
                param.grad = primary_grad
            # If only auxiliary gradient exists, keep current param.grad
        
        # 10. Apply optimizer step
        self.optimizer.step()
        
        # Calculate total loss for logging
        total_loss = primary_loss + self.aux_weight * auxiliary_loss
        
        # Clear memory
        del clean_logits_detached, noisy_logits, clean_probs, noisy_probs
        torch.cuda.empty_cache()
        
        return primary_loss.item(), auxiliary_loss.item(), total_loss.item()
