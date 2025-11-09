"""
Configuration management for DreamGym.

This module provides configuration handling using Hydra/OmegaConf,
allowing for flexible configuration management across the framework.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from omegaconf import OmegaConf, DictConfig
import yaml
from pathlib import Path


@dataclass
class ModelConfig:
    """Configuration for LLM models."""
    name: str = "gpt-4"
    temperature: float = 0.7
    max_tokens: int = 2048
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    model_kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReasoningModelConfig:
    """Configuration for the Reasoning Experience Model."""
    model: ModelConfig = field(default_factory=ModelConfig)
    use_chain_of_thought: bool = True
    validation_threshold: float = 0.7
    max_reasoning_steps: int = 10
    retry_on_invalid: bool = True
    max_retries: int = 3


@dataclass
class BufferConfig:
    """Configuration for Experience Replay Buffer."""
    capacity: int = 100000
    initial_real_data_size: int = 1000
    synthetic_ratio: float = 0.8
    quality_threshold: float = 0.6
    sampling_temperature: float = 1.0
    prioritize_recent: bool = False
    storage_backend: str = "memory"  # "memory", "disk", "distributed"
    storage_path: str = "data/experiences"


@dataclass
class CurriculumConfig:
    """Configuration for Curriculum Task Generator."""
    difficulty_increment: float = 0.1
    success_threshold: float = 0.8
    task_generation_batch: int = 10
    evaluation_window: int = 20
    min_difficulty: float = 0.0
    max_difficulty: float = 1.0
    diversity_weight: float = 0.3


@dataclass
class RLConfig:
    """Configuration for RL training."""
    algorithm: str = "ppo"  # "ppo", "grpo"
    learning_rate: float = 3e-5
    batch_size: int = 64
    num_epochs: int = 5
    clip_range: float = 0.2
    discount_factor: float = 0.99
    gae_lambda: float = 0.95
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    gradient_accumulation_steps: int = 1


@dataclass
class TrainingConfig:
    """Configuration for training pipeline."""
    num_iterations: int = 1000
    episodes_per_iteration: int = 10
    max_episode_steps: int = 50
    eval_frequency: int = 10
    save_frequency: int = 50
    num_eval_episodes: int = 20
    checkpoint_dir: str = "data/checkpoints"
    log_dir: str = "logs"
    use_wandb: bool = False
    wandb_project: str = "dreamgym"
    seed: int = 42


@dataclass
class EnvironmentConfig:
    """Configuration for environment."""
    env_type: str = "webarena"  # "webarena", "alfworld", "taubench"
    env_kwargs: Dict[str, Any] = field(default_factory=dict)
    max_steps: int = 50
    reward_scale: float = 1.0


@dataclass
class DreamGymConfig:
    """Main configuration for the DreamGym framework."""
    reasoning_model: ReasoningModelConfig = field(default_factory=ReasoningModelConfig)
    policy_model: ModelConfig = field(default_factory=ModelConfig)
    buffer: BufferConfig = field(default_factory=BufferConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    
    @classmethod
    def from_yaml(cls, path: str) -> "DreamGymConfig":
        """
        Load configuration from a YAML file.
        
        Args:
            path: Path to the YAML configuration file
            
        Returns:
            DreamGymConfig instance
        """
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        omega_conf = OmegaConf.create(config_dict)
        container = OmegaConf.to_container(omega_conf, resolve=True)
        return cls(**container)  # type: ignore
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "DreamGymConfig":
        """
        Create configuration from a dictionary.
        
        Args:
            config_dict: Configuration dictionary
            
        Returns:
            DreamGymConfig instance
        """
        omega_conf = OmegaConf.structured(cls)
        override_conf = OmegaConf.create(config_dict)
        merged = OmegaConf.merge(omega_conf, override_conf)
        return OmegaConf.to_object(merged)  # type: ignore
    
    def to_yaml(self, path: str):
        """
        Save configuration to a YAML file.
        
        Args:
            path: Path to save the YAML file
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        omega_conf = OmegaConf.structured(self)
        with open(path, 'w') as f:
            OmegaConf.save(omega_conf, f)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.
        
        Returns:
            Configuration dictionary
        """
        omega_conf = OmegaConf.structured(self)
        return OmegaConf.to_container(omega_conf, resolve=True)  # type: ignore


def get_default_config() -> DreamGymConfig:
    """
    Get the default configuration.
    
    Returns:
        Default DreamGymConfig instance
    """
    return DreamGymConfig()


def merge_configs(base: DreamGymConfig, override: Dict[str, Any]) -> DreamGymConfig:
    """
    Merge override configuration into base configuration.
    
    Args:
        base: Base configuration
        override: Override configuration dictionary
        
    Returns:
        Merged configuration
    """
    base_omega = OmegaConf.structured(base)
    override_omega = OmegaConf.create(override)
    merged = OmegaConf.merge(base_omega, override_omega)
    return OmegaConf.to_object(merged)  # type: ignore
