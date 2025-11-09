"""
Experience Replay Buffer for DreamGym.

This module implements the experience replay buffer that stores and manages
both real-world and synthesized experiences to improve training stability
and data efficiency.
"""

from typing import List, Optional, Dict, Any, Tuple
import numpy as np
from collections import deque
import json
import pickle
from pathlib import Path
from datetime import datetime

from dreamgym.core.data_structures import Experience, Episode, SourceType
from dreamgym.core.config import BufferConfig


class ExperienceReplayBuffer:
    """
    Experience replay buffer for storing and sampling experiences.
    
    Supports both in-memory and disk-based storage, quality filtering,
    and various sampling strategies.
    """
    
    def __init__(self, config: BufferConfig):
        """
        Initialize the replay buffer.
        
        Args:
            config: Buffer configuration
        """
        self.config = config
        self.experiences: deque[Experience] = deque(maxlen=config.capacity)
        self.episodes: List[Episode] = []
        
        # Statistics
        self.num_real = 0
        self.num_synthetic = 0
        self.total_added = 0
        
        # Setup storage if needed
        if config.storage_backend == "disk":
            self.storage_path = Path(config.storage_path)
            self.storage_path.mkdir(parents=True, exist_ok=True)
    
    def add_experience(self, experience: Experience) -> bool:
        """
        Add a single experience to the buffer.
        
        Args:
            experience: The experience to add
            
        Returns:
            True if added successfully, False if rejected
        """
        # Check quality threshold
        if experience.quality_score < self.config.quality_threshold:
            return False
        
        # Add to buffer
        self.experiences.append(experience)
        self.total_added += 1
        
        # Update statistics
        if experience.source == SourceType.REAL:
            self.num_real += 1
        else:
            self.num_synthetic += 1
        
        return True
    
    def add_experiences(self, experiences: List[Experience]) -> int:
        """
        Add multiple experiences to the buffer.
        
        Args:
            experiences: List of experiences to add
            
        Returns:
            Number of experiences successfully added
        """
        added_count = 0
        for exp in experiences:
            if self.add_experience(exp):
                added_count += 1
        return added_count
    
    def add_episode(self, episode: Episode) -> bool:
        """
        Add a complete episode to the buffer.
        
        Args:
            episode: The episode to add
            
        Returns:
            True if added successfully
        """
        # Add all experiences from the episode
        added_count = self.add_experiences(episode.experiences)
        
        # Store episode metadata
        self.episodes.append(episode)
        
        return added_count > 0
    
    def sample(
        self,
        batch_size: int,
        prioritize_quality: bool = True,
        task_id: Optional[str] = None
    ) -> List[Experience]:
        """
        Sample a batch of experiences from the buffer.
        
        Args:
            batch_size: Number of experiences to sample
            prioritize_quality: Whether to prioritize high-quality experiences
            task_id: Optional task ID to filter by
            
        Returns:
            List of sampled experiences
        """
        if len(self.experiences) == 0:
            return []
        
        # Filter by task if specified
        available_experiences = list(self.experiences)
        if task_id is not None:
            available_experiences = [
                exp for exp in available_experiences
                if exp.task_id == task_id
            ]
        
        if len(available_experiences) == 0:
            return []
        
        # Determine sampling strategy
        if prioritize_quality:
            # Sample with probability proportional to quality score
            quality_scores = np.array([exp.quality_score for exp in available_experiences])
            
            # Apply temperature scaling
            if self.config.sampling_temperature != 1.0:
                quality_scores = quality_scores ** (1.0 / self.config.sampling_temperature)
            
            # Normalize to probabilities
            probabilities = quality_scores / quality_scores.sum()
            
            # Sample without replacement if possible
            sample_size = min(batch_size, len(available_experiences))
            indices = np.random.choice(
                len(available_experiences),
                size=sample_size,
                replace=False,
                p=probabilities
            )
        else:
            # Uniform random sampling
            sample_size = min(batch_size, len(available_experiences))
            indices = np.random.choice(
                len(available_experiences),
                size=sample_size,
                replace=False
            )
        
        sampled = [available_experiences[i] for i in indices]
        return sampled
    
    def sample_balanced(
        self,
        batch_size: int,
        target_synthetic_ratio: Optional[float] = None
    ) -> List[Experience]:
        """
        Sample a batch with balanced real/synthetic ratio.
        
        Args:
            batch_size: Total batch size
            target_synthetic_ratio: Target ratio of synthetic experiences (0-1)
                                   Uses config default if None
            
        Returns:
            List of sampled experiences
        """
        if target_synthetic_ratio is None:
            target_synthetic_ratio = self.config.synthetic_ratio
        
        # Ensure ratio is a float
        ratio: float = float(target_synthetic_ratio)
        
        # Separate real and synthetic experiences
        real_exps = [exp for exp in self.experiences if exp.source == SourceType.REAL]
        synthetic_exps = [exp for exp in self.experiences if exp.source == SourceType.SYNTHETIC]
        
        # Calculate target counts
        num_synthetic = int(batch_size * ratio)
        num_real = batch_size - num_synthetic
        
        # Sample from each pool
        sampled = []
        
        if len(real_exps) > 0 and num_real > 0:
            real_sample_size = min(num_real, len(real_exps))
            real_indices = np.random.choice(len(real_exps), size=real_sample_size, replace=False)
            sampled.extend([real_exps[i] for i in real_indices])
        
        if len(synthetic_exps) > 0 and num_synthetic > 0:
            synthetic_sample_size = min(num_synthetic, len(synthetic_exps))
            synthetic_indices = np.random.choice(
                len(synthetic_exps),
                size=synthetic_sample_size,
                replace=False
            )
            sampled.extend([synthetic_exps[i] for i in synthetic_indices])
        
        # Shuffle the batch
        np.random.shuffle(sampled)
        
        return sampled
    
    def get_recent_experiences(self, n: int) -> List[Experience]:
        """
        Get the n most recent experiences.
        
        Args:
            n: Number of recent experiences to retrieve
            
        Returns:
            List of recent experiences
        """
        n = min(n, len(self.experiences))
        return list(self.experiences)[-n:]
    
    def filter_by_quality(self, min_quality: float) -> List[Experience]:
        """
        Get all experiences above a quality threshold.
        
        Args:
            min_quality: Minimum quality score
            
        Returns:
            Filtered list of experiences
        """
        return [exp for exp in self.experiences if exp.quality_score >= min_quality]
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get buffer statistics.
        
        Returns:
            Dictionary of statistics
        """
        return {
            "total_experiences": len(self.experiences),
            "num_real": self.num_real,
            "num_synthetic": self.num_synthetic,
            "total_added": self.total_added,
            "num_episodes": len(self.episodes),
            "capacity": self.config.capacity,
            "current_synthetic_ratio": self.num_synthetic / max(1, len(self.experiences)),
            "avg_quality_score": np.mean([exp.quality_score for exp in self.experiences]) if self.experiences else 0.0
        }
    
    def save_to_disk(self, path: Optional[str] = None):
        """
        Save buffer contents to disk.
        
        Args:
            path: Optional custom save path
        """
        if path is None:
            path = str(self.storage_path / f"buffer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl")
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "experiences": [exp.to_dict() for exp in self.experiences],
            "episodes": [ep.to_dict() for ep in self.episodes],
            "statistics": self.get_statistics(),
            "config": self.config.__dict__
        }
        
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"Buffer saved to {path}")
    
    def load_from_disk(self, path: str):
        """
        Load buffer contents from disk.
        
        Args:
            path: Path to load from
        """
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        # Load experiences
        self.experiences.clear()
        for exp_dict in data["experiences"]:
            exp = Experience.from_dict(exp_dict)
            self.experiences.append(exp)
        
        # Load episodes
        self.episodes = [Episode.from_dict(ep_dict) for ep_dict in data["episodes"]]
        
        # Update statistics
        self.num_real = sum(1 for exp in self.experiences if exp.source == SourceType.REAL)
        self.num_synthetic = sum(1 for exp in self.experiences if exp.source == SourceType.SYNTHETIC)
        
        print(f"Buffer loaded from {path}")
        print(f"Loaded {len(self.experiences)} experiences and {len(self.episodes)} episodes")
    
    def load_offline_data(self, data_path: str):
        """
        Load offline real-world data into the buffer.
        
        Args:
            data_path: Path to offline data (JSON or pickle)
        """
        path = Path(data_path)
        
        if not path.exists():
            print(f"Offline data path {data_path} does not exist")
            return
        
        if path.suffix == '.json':
            with open(path, 'r') as f:
                data = json.load(f)
        elif path.suffix == '.pkl':
            with open(path, 'rb') as f:
                data = pickle.load(f)
        else:
            print(f"Unsupported file format: {path.suffix}")
            return
        
        # Load episodes if available
        if "episodes" in data:
            for ep_dict in data["episodes"]:
                episode = Episode.from_dict(ep_dict)
                self.add_episode(episode)
        
        # Load individual experiences if available
        if "experiences" in data:
            for exp_dict in data["experiences"]:
                exp = Experience.from_dict(exp_dict)
                self.add_experience(exp)
        
        print(f"Loaded offline data from {data_path}")
        print(f"Current buffer size: {len(self.experiences)} experiences")
    
    def clear(self):
        """Clear all experiences from the buffer."""
        self.experiences.clear()
        self.episodes.clear()
        self.num_real = 0
        self.num_synthetic = 0
        self.total_added = 0
    
    def __len__(self) -> int:
        """Get the current size of the buffer."""
        return len(self.experiences)
    
    def __repr__(self) -> str:
        """String representation of the buffer."""
        stats = self.get_statistics()
        return f"ExperienceReplayBuffer(size={stats['total_experiences']}, real={stats['num_real']}, synthetic={stats['num_synthetic']})"
