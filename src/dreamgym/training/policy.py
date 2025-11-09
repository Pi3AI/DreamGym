"""
Policy network for DreamGym agents.

This module implements the policy network that maps states to actions,
supporting both LLM-based and traditional neural network policies.
"""

from typing import Dict, Any, Optional, List
import torch
import torch.nn as nn
from abc import ABC, abstractmethod

from dreamgym.core.data_structures import State, Action
from dreamgym.core.config import ModelConfig


class BasePolicy(ABC):
    """Abstract base class for agent policies."""
    
    @abstractmethod
    def get_action(self, state: State, deterministic: bool = False) -> Action:
        """
        Get an action for the given state.
        
        Args:
            state: Current state
            deterministic: Whether to use deterministic policy
            
        Returns:
            Selected action
        """
        pass
    
    @abstractmethod
    def get_action_log_prob(self, state: State, action: Action) -> float:
        """
        Get the log probability of an action.
        
        Args:
            state: State
            action: Action
            
        Returns:
            Log probability
        """
        pass
    
    @abstractmethod
    def update(self, *args, **kwargs):
        """Update the policy parameters."""
        pass


class LLMPolicy(BasePolicy):
    """
    LLM-based policy that uses language models for action selection.
    
    This is the primary policy type for DreamGym, using few-shot prompting
    and instruction following to generate actions.
    """
    
    def __init__(self, config: ModelConfig, llm_client: Optional[Any] = None):
        """
        Initialize the LLM policy.
        
        Args:
            config: Model configuration
            llm_client: LLM client for inference
        """
        self.config = config
        self.llm_client = llm_client
        self.action_history: List[Dict[str, Any]] = []
        
    def get_action(self, state: State, deterministic: bool = False) -> Action:
        """
        Get an action using the LLM.
        
        Args:
            state: Current state
            deterministic: Whether to use deterministic sampling
            
        Returns:
            Generated action
        """
        prompt = self._build_action_prompt(state)
        
        temperature = 0.0 if deterministic else self.config.temperature
        
        try:
            response = self._query_llm(prompt, temperature)
            action = self._parse_action_response(response)
            
            # Record for logging
            self.action_history.append({
                "state": state.to_dict(),
                "action": action.to_dict(),
                "response": response
            })
            
            return action
            
        except Exception as e:
            print(f"Action generation failed: {e}")
            # Return a fallback action
            return Action(action="wait", metadata={"error": str(e)})
    
    def _build_action_prompt(self, state: State) -> str:
        """
        Build the prompt for action generation.
        
        Args:
            state: Current state
            
        Returns:
            Prompt string
        """
        prompt = f"""You are an autonomous agent. Based on the current state, select the next action to take.

Current State:
{state.observation}

Please respond with the action you want to take. Format your response as:
Action: <your action here>

Choose an action that will help accomplish the task.
"""
        return prompt
    
    def _query_llm(self, prompt: str, temperature: float) -> str:
        """
        Query the LLM.
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            
        Returns:
            LLM response
        """
        if self.llm_client is None:
            # Mock response for testing
            return "Action: proceed"
        
        response = self.llm_client.generate(
            prompt=prompt,
            temperature=temperature,
            max_tokens=self.config.max_tokens
        )
        return response
    
    def _parse_action_response(self, response: str) -> Action:
        """
        Parse the LLM response to extract action.
        
        Args:
            response: LLM response
            
        Returns:
            Parsed action
        """
        # Simple parsing - extract action after "Action:" marker
        if "Action:" in response:
            action_text = response.split("Action:")[1].strip().split("\n")[0]
        else:
            action_text = response.strip()
        
        return Action(
            action=action_text,
            metadata={"raw_response": response}
        )
    
    def get_action_log_prob(self, state: State, action: Action) -> float:
        """
        Get log probability of an action (not directly supported by LLMs).
        
        For LLM policies, we approximate this using a heuristic.
        
        Args:
            state: State
            action: Action
            
        Returns:
            Approximate log probability
        """
        # For LLMs, we approximate log prob
        # In practice, this would use the LLM's token probabilities
        return -1.0  # Placeholder
    
    def update(self, experiences: List[Any], **kwargs):
        """
        Update the policy (for LLMs, this might be fine-tuning).
        
        Args:
            experiences: Training experiences
            **kwargs: Additional arguments
        """
        # For base LLM policies, no update is performed
        # Subclasses could implement fine-tuning here
        pass
    
    def save(self, path: str):
        """Save policy state."""
        # For LLM policies, save configuration and history
        import json
        with open(path, 'w') as f:
            json.dump({
                "config": self.config.__dict__,
                "action_history": self.action_history[-100:]  # Last 100 actions
            }, f, indent=2)
    
    def load(self, path: str):
        """Load policy state."""
        import json
        with open(path, 'r') as f:
            data = json.load(f)
            self.action_history = data.get("action_history", [])


class ValueNetwork(nn.Module):
    """
    Value network for estimating state values.
    
    Used in PPO and other policy gradient methods.
    """
    
    def __init__(self, state_dim: int, hidden_dim: int = 256):
        """
        Initialize the value network.
        
        Args:
            state_dim: Dimension of state representation
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass to estimate value.
        
        Args:
            state: State tensor
            
        Returns:
            Value estimate
        """
        return self.network(state)


class PolicyValueNetwork(nn.Module):
    """
    Combined policy and value network.
    
    Shares representations between policy and value estimation.
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        """
        Initialize the network.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            hidden_dim: Hidden dimension
        """
        super().__init__()
        
        # Shared feature extraction
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Policy head
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
        
        # Value head
        self.value_head = nn.Linear(hidden_dim, 1)
    
    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            state: State tensor
            
        Returns:
            Tuple of (action_probs, value)
        """
        features = self.shared(state)
        action_probs = self.policy_head(features)
        value = self.value_head(features)
        return action_probs, value
