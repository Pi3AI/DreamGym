"""
Core data structures for the DreamGym framework.

This module defines the fundamental data types used throughout the system:
- Experience: A single state-action-reward transition
- Task: A task specification with difficulty and success criteria
- State: Environment state representation
- Action: Agent action representation
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from datetime import datetime
from enum import Enum


class SourceType(Enum):
    """Source of an experience."""
    REAL = "real"
    SYNTHETIC = "synthetic"


class TaskType(Enum):
    """Type/domain of a task."""
    WEBARENA = "webarena"
    ALFWORLD = "alfworld"
    TAUBENCH = "taubench"
    CUSTOM = "custom"


@dataclass
class State:
    """
    Represents the state of an environment at a given timestep.
    
    Attributes:
        observation: The raw observation from the environment (can be text, dict, etc.)
        metadata: Additional metadata about the state
        timestep: The timestep in the episode
    """
    observation: Any
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestep: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary format."""
        return {
            "observation": self.observation,
            "metadata": self.metadata,
            "timestep": self.timestep
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "State":
        """Create state from dictionary."""
        return cls(
            observation=data["observation"],
            metadata=data.get("metadata", {}),
            timestep=data.get("timestep", 0)
        )


@dataclass
class Action:
    """
    Represents an action taken by the agent.
    
    Attributes:
        action: The action content (can be text, dict, etc.)
        action_type: Type of action (optional)
        metadata: Additional metadata about the action
    """
    action: Any
    action_type: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert action to dictionary format."""
        return {
            "action": self.action,
            "action_type": self.action_type,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Action":
        """Create action from dictionary."""
        return cls(
            action=data["action"],
            action_type=data.get("action_type"),
            metadata=data.get("metadata", {})
        )


@dataclass
class Experience:
    """
    Represents a single experience (state-action-reward transition).
    
    This is the fundamental unit stored in the experience replay buffer.
    
    Attributes:
        state: The starting state
        action: The action taken
        next_state: The resulting state
        reward: The reward received
        done: Whether the episode terminated
        source: Whether this is real or synthetic data
        quality_score: Quality metric for this experience (0-1)
        task_id: Identifier for the associated task
        episode_id: Identifier for the episode this belongs to
        timestamp: When this experience was generated
        reasoning_chain: Step-by-step reasoning (for synthetic experiences)
        metadata: Additional metadata
    """
    state: State
    action: Action
    next_state: State
    reward: float
    done: bool
    source: SourceType
    quality_score: float = 1.0
    task_id: str = ""
    episode_id: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    reasoning_chain: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert experience to dictionary format."""
        return {
            "state": self.state.to_dict(),
            "action": self.action.to_dict(),
            "next_state": self.next_state.to_dict(),
            "reward": self.reward,
            "done": self.done,
            "source": self.source.value,
            "quality_score": self.quality_score,
            "task_id": self.task_id,
            "episode_id": self.episode_id,
            "timestamp": self.timestamp.isoformat(),
            "reasoning_chain": self.reasoning_chain,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Experience":
        """Create experience from dictionary."""
        return cls(
            state=State.from_dict(data["state"]),
            action=Action.from_dict(data["action"]),
            next_state=State.from_dict(data["next_state"]),
            reward=data["reward"],
            done=data["done"],
            source=SourceType(data["source"]),
            quality_score=data.get("quality_score", 1.0),
            task_id=data.get("task_id", ""),
            episode_id=data.get("episode_id", ""),
            timestamp=datetime.fromisoformat(data["timestamp"]) if isinstance(data.get("timestamp"), str) else data.get("timestamp", datetime.now()),
            reasoning_chain=data.get("reasoning_chain"),
            metadata=data.get("metadata", {})
        )


@dataclass
class Task:
    """
    Represents a task for the agent to complete.
    
    Attributes:
        task_id: Unique identifier for the task
        description: Natural language description of the task
        task_type: The type/domain of the task
        difficulty_level: Estimated difficulty (0-1 scale)
        success_criteria: Criteria for task completion
        constraints: Task-specific constraints or limitations
        dependencies: Required capabilities or prerequisite tasks
        metadata: Additional task metadata
    """
    task_id: str
    description: str
    task_type: TaskType
    difficulty_level: float = 0.5
    success_criteria: Dict[str, Any] = field(default_factory=dict)
    constraints: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert task to dictionary format."""
        return {
            "task_id": self.task_id,
            "description": self.description,
            "task_type": self.task_type.value,
            "difficulty_level": self.difficulty_level,
            "success_criteria": self.success_criteria,
            "constraints": self.constraints,
            "dependencies": self.dependencies,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Task":
        """Create task from dictionary."""
        return cls(
            task_id=data["task_id"],
            description=data["description"],
            task_type=TaskType(data["task_type"]),
            difficulty_level=data.get("difficulty_level", 0.5),
            success_criteria=data.get("success_criteria", {}),
            constraints=data.get("constraints", []),
            dependencies=data.get("dependencies", []),
            metadata=data.get("metadata", {})
        )


@dataclass
class Episode:
    """
    Represents a complete episode (sequence of experiences).
    
    Attributes:
        episode_id: Unique identifier
        task: The task being performed
        experiences: List of experiences in this episode
        total_reward: Sum of all rewards
        success: Whether the task was successfully completed
        num_steps: Number of steps taken
        metadata: Additional episode metadata
    """
    episode_id: str
    task: Task
    experiences: List[Experience] = field(default_factory=list)
    total_reward: float = 0.0
    success: bool = False
    num_steps: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_experience(self, experience: Experience):
        """Add an experience to the episode."""
        self.experiences.append(experience)
        self.total_reward += experience.reward
        self.num_steps += 1
        if experience.done:
            self.success = experience.reward > 0  # Simple heuristic
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert episode to dictionary format."""
        return {
            "episode_id": self.episode_id,
            "task": self.task.to_dict(),
            "experiences": [exp.to_dict() for exp in self.experiences],
            "total_reward": self.total_reward,
            "success": self.success,
            "num_steps": self.num_steps,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Episode":
        """Create episode from dictionary."""
        episode = cls(
            episode_id=data["episode_id"],
            task=Task.from_dict(data["task"]),
            experiences=[Experience.from_dict(exp) for exp in data.get("experiences", [])],
            total_reward=data.get("total_reward", 0.0),
            success=data.get("success", False),
            num_steps=data.get("num_steps", 0),
            metadata=data.get("metadata", {})
        )
        return episode
