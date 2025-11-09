"""
Proximal Policy Optimization (PPO) implementation for DreamGym.

This module implements the PPO algorithm adapted for LLM-based agents,
with support for both traditional neural policies and LLM policies.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from dataclasses import dataclass

from dreamgym.core.data_structures import Experience
from dreamgym.core.config import RLConfig


@dataclass
class PPOBatch:
    """Batch of data for PPO training."""
    states: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    values: torch.Tensor


class PPOTrainer:
    """
    PPO trainer for policy optimization.
    
    Implements the Proximal Policy Optimization algorithm with
    clipped objective and value function learning.
    """
    
    def __init__(
        self,
        policy: Any,
        value_network: Optional[nn.Module],
        config: RLConfig,
        device: str = "cpu"
    ):
        """
        Initialize PPO trainer.
        
        Args:
            policy: Policy to train
            value_network: Value network (optional, for critic)
            config: RL training configuration
            device: Device for training ('cpu' or 'cuda')
        """
        self.policy = policy
        self.value_network = value_network
        self.config = config
        self.device = device
        
        # Optimizers
        if value_network is not None:
            self.value_network.to(device)
            self.value_optimizer = optim.Adam(
                value_network.parameters(),
                lr=config.learning_rate
            )
        
        # Training statistics
        self.update_count = 0
        self.total_policy_loss = 0.0
        self.total_value_loss = 0.0
        self.total_entropy = 0.0
    
    def compute_advantages(
        self,
        experiences: List[Experience],
        gamma: Optional[float] = None,
        lam: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute advantages using Generalized Advantage Estimation (GAE).
        
        Args:
            experiences: List of experiences
            gamma: Discount factor (uses config default if None)
            lam: GAE lambda (uses config default if None)
            
        Returns:
            Tuple of (advantages, returns)
        """
        if gamma is None:
            gamma = self.config.discount_factor
        if lam is None:
            lam = self.config.gae_lambda
        
        n = len(experiences)
        advantages = np.zeros(n)
        returns = np.zeros(n)
        
        # Get values from value network
        if self.value_network is not None:
            with torch.no_grad():
                # Convert states to tensor (simplified - would need proper encoding)
                values = np.array([0.0] * n)  # Placeholder
        else:
            values = np.zeros(n)
        
        # Compute GAE advantages
        gae = 0
        for t in reversed(range(n)):
            if t == n - 1:
                next_value = 0.0 if experiences[t].done else values[t]
            else:
                next_value = values[t + 1]
            
            delta = experiences[t].reward + gamma * next_value - values[t]
            gae = delta + gamma * lam * gae * (1 - int(experiences[t].done))
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages, returns
    
    def update(self, experiences: List[Experience]) -> Dict[str, float]:
        """
        Perform PPO update with the given experiences.
        
        Args:
            experiences: Training experiences
            
        Returns:
            Dictionary of training metrics
        """
        if len(experiences) == 0:
            return {}
        
        # Compute advantages and returns
        advantages, returns = self.compute_advantages(experiences)
        
        # Prepare batch data
        batch = self._prepare_batch(experiences, advantages, returns)
        
        # Perform multiple epochs of updates
        metrics = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "kl_divergence": [],
            "clip_fraction": []
        }
        
        for epoch in range(self.config.num_epochs):
            epoch_metrics = self._update_epoch(batch)
            for key, value in epoch_metrics.items():
                metrics[key].append(value)
        
        # Average metrics
        avg_metrics = {key: np.mean(values) for key, values in metrics.items()}
        
        self.update_count += 1
        return avg_metrics
    
    def _prepare_batch(
        self,
        experiences: List[Experience],
        advantages: np.ndarray,
        returns: np.ndarray
    ) -> PPOBatch:
        """
        Prepare batch data for training.
        
        Args:
            experiences: List of experiences
            advantages: Computed advantages
            returns: Computed returns
            
        Returns:
            PPOBatch object
        """
        # This is a simplified version
        # In practice, we'd need to properly encode states and actions
        
        n = len(experiences)
        
        # Placeholder tensors - would need proper encoding
        states = torch.zeros((n, 128), device=self.device)
        actions = torch.zeros((n, 1), device=self.device)
        old_log_probs = torch.zeros(n, device=self.device)
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        values = torch.zeros(n, device=self.device)
        
        return PPOBatch(
            states=states,
            actions=actions,
            old_log_probs=old_log_probs,
            advantages=advantages_tensor,
            returns=returns_tensor,
            values=values
        )
    
    def _update_epoch(self, batch: PPOBatch) -> Dict[str, float]:
        """
        Perform one epoch of PPO update.
        
        Args:
            batch: Training batch
            
        Returns:
            Epoch metrics
        """
        # For LLM policies, we would use RLHF-style updates
        # This is a simplified placeholder
        
        metrics = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "kl_divergence": 0.0,
            "clip_fraction": 0.0
        }
        
        if self.value_network is not None:
            # Update value network
            value_loss = self._update_value_network(batch)
            metrics["value_loss"] = value_loss
        
        return metrics
    
    def _update_value_network(self, batch: PPOBatch) -> float:
        """
        Update the value network.
        
        Args:
            batch: Training batch
            
        Returns:
            Value loss
        """
        # Predict values
        predicted_values = self.value_network(batch.states).squeeze()
        
        # Compute value loss (MSE)
        value_loss = nn.MSELoss()(predicted_values, batch.returns)
        
        # Backward and optimize
        self.value_optimizer.zero_grad()
        value_loss.backward()
        
        # Gradient clipping
        if self.config.max_grad_norm > 0:
            nn.utils.clip_grad_norm_(
                self.value_network.parameters(),
                self.config.max_grad_norm
            )
        
        self.value_optimizer.step()
        
        return value_loss.item()
    
    def _compute_policy_loss(
        self,
        new_log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute clipped PPO policy loss.
        
        Args:
            new_log_probs: New policy log probabilities
            old_log_probs: Old policy log probabilities
            advantages: Advantage estimates
            
        Returns:
            Tuple of (loss, metrics)
        """
        # Compute probability ratio
        ratio = torch.exp(new_log_probs - old_log_probs)
        
        # Clipped surrogate objective
        surr1 = ratio * advantages
        surr2 = torch.clamp(
            ratio,
            1.0 - self.config.clip_range,
            1.0 + self.config.clip_range
        ) * advantages
        
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # Compute metrics
        with torch.no_grad():
            clip_fraction = ((ratio - 1.0).abs() > self.config.clip_range).float().mean()
            kl_divergence = (old_log_probs - new_log_probs).mean()
        
        metrics = {
            "clip_fraction": clip_fraction.item(),
            "kl_divergence": kl_divergence.item()
        }
        
        return policy_loss, metrics
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get training statistics.
        
        Returns:
            Statistics dictionary
        """
        return {
            "update_count": self.update_count,
            "avg_policy_loss": self.total_policy_loss / max(1, self.update_count),
            "avg_value_loss": self.total_value_loss / max(1, self.update_count),
            "avg_entropy": self.total_entropy / max(1, self.update_count)
        }
    
    def save_checkpoint(self, path: str):
        """
        Save training checkpoint.
        
        Args:
            path: Path to save checkpoint
        """
        checkpoint = {
            "update_count": self.update_count,
            "config": self.config.__dict__ if hasattr(self.config, '__dict__') else {},
        }
        
        if self.value_network is not None:
            checkpoint["value_network"] = self.value_network.state_dict()
            checkpoint["value_optimizer"] = self.value_optimizer.state_dict()
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        """
        Load training checkpoint.
        
        Args:
            path: Path to load checkpoint from
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.update_count = checkpoint.get("update_count", 0)
        
        if self.value_network is not None and "value_network" in checkpoint:
            self.value_network.load_state_dict(checkpoint["value_network"])
            self.value_optimizer.load_state_dict(checkpoint["value_optimizer"])
        
        print(f"Checkpoint loaded from {path}")
