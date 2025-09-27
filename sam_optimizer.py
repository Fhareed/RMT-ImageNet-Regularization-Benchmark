import torch


class SAM(torch.optim.Optimizer):
    """
    Sharpness-Aware Minimization (SAM) Optimizer
    
    SAM seeks parameters that lie in neighborhoods having uniformly low loss,
    improving generalization by finding flatter minima.
    
    Args:
        params: Model parameters
        base_optimizer: Base optimizer class (SGD, Adam, etc.)
        rho: Perturbation radius for adversarial step (default: 0.05)
        adaptive: Whether to scale perturbation by parameter magnitude (default: False)
        **kwargs: Additional arguments passed to base optimizer
    """
    
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        """
        First step: Move to adversarial point by climbing gradient
        """
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)

            for p in group["params"]:
                if p.grad is None: 
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)  # climb to the local maximum "w + e(w)"

        if zero_grad: 
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        """
        Second step: Restore original weights and update using adversarial gradient
        """
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: 
                    continue
                p.data = self.state[p]["old_p"]  # get back to "w" from "w + e(w)"

        self.base_optimizer.step()  # do the actual "sharpness-aware" update

        if zero_grad: 
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        """
        Standard step function - requires closure for SAM
        """
        assert closure is not None, "SAM requires closure, but it was not provided"
        closure = torch.enable_grad()(closure)  # the closure should do a full forward-backward pass

        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        """
        Compute the norm of gradients across all parameters
        """
        shared_device = self.param_groups[0]["params"][0].device
        grad_norms = [
            ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
            for group in self.param_groups for p in group["params"]
            if p.grad is not None
        ]
        
        if len(grad_norms) == 0:
            # No gradients available, return zero norm
            return torch.tensor(0.0, device=shared_device)
        
        norm = torch.norm(torch.stack(grad_norms), p=2)
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


class SAMTrainer:
    """
    SAM Training Wrapper for RMT
    
    This class provides an easy interface to use SAM with existing training loops
    without modifying the core engine.
    """
    
    def __init__(self, model, base_optimizer_class, rho=0.05, adaptive=False, **optimizer_kwargs):
        """
        Initialize SAM trainer
        
        Args:
            model: The model to train
            base_optimizer_class: Base optimizer class (torch.optim.SGD, torch.optim.Adam, etc.)
            rho: SAM perturbation radius
            adaptive: Whether to use adaptive perturbation scaling
            **optimizer_kwargs: Arguments for base optimizer (lr, weight_decay, etc.)
        """
        self.model = model
        self.rho = rho
        self.adaptive = adaptive
        
        # Create SAM optimizer
        self.optimizer = SAM(
            model.parameters(), 
            base_optimizer_class, 
            rho=rho, 
            adaptive=adaptive, 
            **optimizer_kwargs
        )
        
        print(f"🔧 SAM optimizer initialized:")
        print(f"   Rho: {rho}")
        print(f"   Adaptive: {adaptive}")
        print(f"   Base optimizer: {base_optimizer_class.__name__}")
    
    def sam_step(self, inputs, targets, criterion, scaler=None):
        """
        Perform one SAM training step
        
        Args:
            inputs: Input batch
            targets: Target labels
            criterion: Loss function
            scaler: GradScaler for mixed precision (optional)
            
        Returns:
            loss: The computed loss value
        """
        
        def closure():
            # Standard forward pass (no mixed precision for SAM with NativeScaler)
            outputs = self.model(inputs)
            # Check if criterion is DistillationLoss (needs 3 args) or regular loss (needs 2 args)
            if hasattr(criterion, 'distillation_type'):
                loss = criterion(inputs, outputs, targets)
            else:
                loss = criterion(outputs, targets)
            loss.backward()
            return loss
        
        # Manual SAM implementation to ensure proper gradient computation
        # First forward pass to compute gradients
        self.optimizer.zero_grad()
        loss = closure()
        
        # First step: move to adversarial point
        self.optimizer.first_step(zero_grad=True)
        
        # Second forward pass at adversarial point
        loss = closure()
        
        # Second step: update with adversarial gradients
        self.optimizer.second_step(zero_grad=True)
        
        return loss.item()
    
    def standard_step(self, inputs, targets, criterion, scaler=None):
        """
        Perform standard training step (fallback to base optimizer behavior)
        
        Args:
            inputs: Input batch
            targets: Target labels  
            criterion: Loss function
            scaler: GradScaler for mixed precision (optional)
            
        Returns:
            loss: The computed loss value
        """
        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = self.model(inputs)
                # Check if criterion is DistillationLoss (needs 3 args) or regular loss (needs 2 args)
                if hasattr(criterion, 'distillation_type'):
                    loss = criterion(inputs, outputs, targets)
                else:
                    loss = criterion(outputs, targets)
            
            scaler.scale(loss).backward()
            scaler.step(self.optimizer.base_optimizer)
            scaler.update()
            self.optimizer.zero_grad()
        else:
            outputs = self.model(inputs)
            # Check if criterion is DistillationLoss (needs 3 args) or regular loss (needs 2 args)
            if hasattr(criterion, 'distillation_type'):
                loss = criterion(inputs, outputs, targets)
            else:
                loss = criterion(outputs, targets)
            loss.backward()
            self.optimizer.base_optimizer.step()
            self.optimizer.zero_grad()
        
        return loss.item()
    
    def zero_grad(self):
        """Zero gradients"""
        self.optimizer.zero_grad()
    
    def state_dict(self):
        """Get optimizer state dict"""
        return self.optimizer.state_dict()
    
    def load_state_dict(self, state_dict):
        """Load optimizer state dict"""
        self.optimizer.load_state_dict(state_dict)


def create_sam_optimizer(model, base_optimizer_name='SGD', rho=0.05, adaptive=False, **optimizer_kwargs):
    """
    Factory function to create SAM optimizer
    
    Args:
        model: Model to optimize
        base_optimizer_name: Name of base optimizer ('SGD', 'Adam', 'AdamW')
        rho: SAM perturbation radius
        adaptive: Whether to use adaptive perturbation
        **optimizer_kwargs: Base optimizer arguments
        
    Returns:
        SAMTrainer instance
    """
    
    # Map optimizer names to classes
    optimizer_map = {
        'SGD': torch.optim.SGD,
        'Adam': torch.optim.Adam,
        'AdamW': torch.optim.AdamW,
    }
    
    if base_optimizer_name not in optimizer_map:
        raise ValueError(f"Unsupported optimizer: {base_optimizer_name}. "
                        f"Supported: {list(optimizer_map.keys())}")
    
    base_optimizer_class = optimizer_map[base_optimizer_name]
    
    # Filter optimizer kwargs based on optimizer type
    filtered_kwargs = {}
    for key, value in optimizer_kwargs.items():
        if key == 'momentum' and base_optimizer_name in ['Adam', 'AdamW']:
            # Skip momentum for Adam/AdamW optimizers
            continue
        elif key == 'betas' and base_optimizer_name == 'SGD':
            # Skip betas for SGD optimizer
            continue
        elif value is not None:  # Only include non-None values
            filtered_kwargs[key] = value
    
    return SAMTrainer(
        model=model,
        base_optimizer_class=base_optimizer_class,
        rho=rho,
        adaptive=adaptive,
        **filtered_kwargs
    ) 
