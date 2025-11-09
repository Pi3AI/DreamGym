"""
Base environment interface for DreamGym.

This module defines the abstract interface that all environments must implement
to work with the DreamGym framework.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple, Optional
from dreamgym.core.data_structures import State, Action, Task


class BaseEnvironment(ABC):
    """
    Abstract base class for all environments in DreamGym.
    
    All environments (WebArena, ALFWorld, Tau-Bench, etc.) must implement
    this interface to ensure compatibility with the framework.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the environment.
        
        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
        self._current_state: Optional[State] = None
        self._current_task: Optional[Task] = None
        self._episode_step: int = 0
        
    @abstractmethod
    def reset(self, task: Task) -> State:
        """
        Reset the environment for a new episode with the given task.
        
        Args:
            task: The task specification for this episode
            
        Returns:
            The initial state
        """
        pass
    
    @abstractmethod
    def step(self, action: Action) -> Tuple[State, float, bool, Dict[str, Any]]:
        """
        Execute an action in the environment.
        
        Args:
            action: The action to execute
            
        Returns:
            A tuple containing:
                - next_state: The state after executing the action
                - reward: The reward received
                - done: Whether the episode has terminated
                - info: Additional information dictionary
        """
        pass
    
    @abstractmethod
    def validate_action(self, action: Action) -> bool:
        """
        Check if an action is valid in the current state.
        
        Args:
            action: The action to validate
            
        Returns:
            True if the action is valid, False otherwise
        """
        pass
    
    @abstractmethod
    def get_state(self) -> State:
        """
        Get the current state of the environment.
        
        Returns:
            The current state
        """
        pass
    
    @abstractmethod
    def get_reward(self, state: State, action: Action, next_state: State) -> float:
        """
        Calculate the reward for a state-action-next_state transition.
        
        This can be used for custom reward shaping or verification.
        
        Args:
            state: The starting state
            action: The action taken
            next_state: The resulting state
            
        Returns:
            The reward value
        """
        pass
    
    @abstractmethod
    def render(self, mode: str = "human") -> Any:
        """
        Render the environment (for visualization/debugging).
        
        Args:
            mode: The rendering mode ('human', 'rgb_array', etc.)
            
        Returns:
            Rendered output (depends on mode)
        """
        pass
    
    def close(self):
        """Clean up environment resources."""
        pass
    
    @property
    def current_task(self) -> Optional[Task]:
        """Get the current task."""
        return self._current_task
    
    @property
    def episode_step(self) -> int:
        """Get the current episode step count."""
        return self._episode_step


class EnvironmentWrapper(BaseEnvironment):
    """
    Wrapper for existing environments to adapt them to the DreamGym interface.
    
    This can be used to wrap environments from other frameworks (gym, etc.)
    """
    
    def __init__(self, env: Any, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the wrapper.
        
        Args:
            env: The underlying environment to wrap
            config: Optional configuration
        """
        super().__init__(config)
        self.env = env
        
    def reset(self, task: Task) -> State:
        """Reset the wrapped environment."""
        self._current_task = task
        self._episode_step = 0
        obs = self.env.reset()
        self._current_state = State(
            observation=obs,
            metadata={"task_id": task.task_id},
            timestep=0
        )
        return self._current_state
    
    def step(self, action: Action) -> Tuple[State, float, bool, Dict[str, Any]]:
        """Execute action in wrapped environment."""
        self._episode_step += 1
        
        # Extract action value (depends on environment)
        action_value = action.action
        
        obs, reward, done, info = self.env.step(action_value)
        
        next_state = State(
            observation=obs,
            metadata=info,
            timestep=self._episode_step
        )
        
        self._current_state = next_state
        return next_state, reward, done, info
    
    def validate_action(self, action: Action) -> bool:
        """Validate action (basic implementation)."""
        # Basic validation - can be overridden
        return action.action is not None
    
    def get_state(self) -> State:
        """Get current state."""
        return self._current_state
    
    def get_reward(self, state: State, action: Action, next_state: State) -> float:
        """Calculate reward (uses environment's reward function)."""
        # For wrapped environments, reward is computed by the underlying env
        # This is a fallback implementation
        return 0.0
    
    def render(self, mode: str = "human") -> Any:
        """Render the wrapped environment."""
        if hasattr(self.env, 'render'):
            return self.env.render(mode=mode)
        return None
    
    def close(self):
        """Close the wrapped environment."""
        if hasattr(self.env, 'close'):
            self.env.close()
