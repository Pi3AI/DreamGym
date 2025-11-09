"""
Main training loop for DreamGym.

This module integrates all components (Reasoning Model, Replay Buffer,
Curriculum Generator, and RL Trainer) into a unified training pipeline.
"""

from typing import Dict, Any, Optional, List
import numpy as np
from pathlib import Path
from datetime import datetime
import json
from tqdm import tqdm

from dreamgym.core.data_structures import Episode, Task, TaskType, State, Action, Experience, SourceType
from dreamgym.core.config import DreamGymConfig
from dreamgym.models.reasoning_model import ReasoningExperienceModel
from dreamgym.models.replay_buffer import ExperienceReplayBuffer
from dreamgym.models.curriculum_generator import CurriculumTaskGenerator
from dreamgym.training.policy import LLMPolicy
from dreamgym.training.ppo import PPOTrainer
from dreamgym.environments.base_env import BaseEnvironment


class DreamGymTrainer:
    """
    Main trainer that orchestrates the DreamGym framework.
    
    Integrates all core components and manages the training loop.
    """
    
    def __init__(
        self,
        config: DreamGymConfig,
        environment: Optional[BaseEnvironment] = None,
        llm_client: Optional[Any] = None
    ):
        """
        Initialize the DreamGym trainer.
        
        Args:
            config: DreamGym configuration
            environment: Optional environment (for real interactions)
            llm_client: Optional LLM client for models
        """
        self.config = config
        self.environment = environment
        self.llm_client = llm_client
        
        # Initialize core components
        self.reasoning_model = ReasoningExperienceModel(
            config.reasoning_model,
            llm_client
        )
        
        self.replay_buffer = ExperienceReplayBuffer(config.buffer)
        
        self.curriculum_generator = CurriculumTaskGenerator(
            config.curriculum,
            TaskType(config.environment.env_type)
        )
        
        self.policy = LLMPolicy(config.policy_model, llm_client)
        
        self.ppo_trainer = PPOTrainer(
            policy=self.policy,
            value_network=None,  # Can be added later
            config=config.rl
        )
        
        # Training state
        self.iteration = 0
        self.total_episodes = 0
        self.training_history: List[Dict[str, Any]] = []
        
        # Setup logging
        self.log_dir = Path(config.training.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.checkpoint_dir = Path(config.training.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def train(self):
        """
        Main training loop.
        
        Runs for the configured number of iterations, generating tasks,
        collecting experiences, and updating the policy.
        """
        print("=" * 60)
        print("Starting DreamGym Training")
        print("=" * 60)
        print(f"Configuration:")
        print(f"  Iterations: {self.config.training.num_iterations}")
        print(f"  Episodes per iteration: {self.config.training.episodes_per_iteration}")
        print(f"  RL Algorithm: {self.config.rl.algorithm}")
        print(f"  Environment: {self.config.environment.env_type}")
        print("=" * 60)
        
        # Load offline data if available
        self._load_offline_data()
        
        # Main training loop
        for iteration in tqdm(range(self.config.training.num_iterations), desc="Training"):
            self.iteration = iteration
            
            # Generate new tasks
            tasks = self._generate_tasks()
            
            # Collect episodes (synthetic or real)
            episodes = self._collect_episodes(tasks)
            
            # Store episodes in replay buffer
            for episode in episodes:
                self.replay_buffer.add_episode(episode)
                self.curriculum_generator.update_performance(episode)
            
            # Sample experiences and update policy
            if len(self.replay_buffer) >= self.config.rl.batch_size:
                self._update_policy()
            
            # Evaluation
            if (iteration + 1) % self.config.training.eval_frequency == 0:
                self._evaluate()
            
            # Save checkpoint
            if (iteration + 1) % self.config.training.save_frequency == 0:
                self._save_checkpoint()
        
        print("=" * 60)
        print("Training Complete!")
        print("=" * 60)
        self._save_final_results()
    
    def _load_offline_data(self):
        """Load offline real-world data if available."""
        offline_path = Path("data/offline/experiences.json")
        if offline_path.exists():
            print(f"Loading offline data from {offline_path}")
            self.replay_buffer.load_offline_data(str(offline_path))
        else:
            print("No offline data found. Starting with empty buffer.")
    
    def _generate_tasks(self) -> List[Task]:
        """
        Generate new tasks for this iteration.
        
        Returns:
            List of generated tasks
        """
        num_tasks = min(
            self.config.curriculum.task_generation_batch,
            self.config.training.episodes_per_iteration
        )
        
        tasks = self.curriculum_generator.generate_tasks(
            num_tasks=num_tasks,
            llm_client=self.llm_client
        )
        
        return tasks
    
    def _collect_episodes(self, tasks: List[Task]) -> List[Episode]:
        """
        Collect episodes using synthetic or real rollouts.
        
        Args:
            tasks: Tasks to execute
            
        Returns:
            List of completed episodes
        """
        episodes = []
        
        for task in tasks:
            # Use synthetic rollout via reasoning model
            episode = self._synthetic_rollout(task)
            if episode:
                episodes.append(episode)
                self.total_episodes += 1
        
        return episodes
    
    def _synthetic_rollout(self, task: Task) -> Optional[Episode]:
        """
        Perform a synthetic episode rollout using the reasoning model.
        
        Args:
            task: Task to execute
            
        Returns:
            Completed episode or None
        """
        episode_id = f"episode_{self.total_episodes:06d}"
        episode = Episode(episode_id=episode_id, task=task)
        
        # Initialize state (simplified)
        state = State(
            observation=f"Starting task: {task.description}",
            metadata={"task_id": task.task_id},
            timestep=0
        )
        
        # Rollout loop
        for step in range(self.config.training.max_episode_steps):
            # Get action from policy
            action = self.policy.get_action(state)
            
            # Generate next state using reasoning model
            experience = self.reasoning_model.generate_experience(
                state=state,
                action=action,
                task=task,
                episode_id=episode_id
            )
            
            if experience is None:
                # Failed to generate experience
                break
            
            # Add experience to episode
            episode.add_experience(experience)
            
            # Check if done
            if experience.done:
                break
            
            # Move to next state
            state = experience.next_state
        
        return episode
    
    def _update_policy(self):
        """Update the policy using experiences from the replay buffer."""
        # Sample experiences
        experiences = self.replay_buffer.sample_balanced(
            batch_size=self.config.rl.batch_size,
            target_synthetic_ratio=self.config.buffer.synthetic_ratio
        )
        
        if len(experiences) == 0:
            return
        
        # Update with PPO
        metrics = self.ppo_trainer.update(experiences)
        
        # Log metrics
        self.training_history.append({
            "iteration": self.iteration,
            "metrics": metrics,
            "buffer_stats": self.replay_buffer.get_statistics(),
            "curriculum_stats": self.curriculum_generator.get_statistics()
        })
    
    def _evaluate(self):
        """Evaluate the current policy."""
        print(f"\n--- Evaluation at Iteration {self.iteration + 1} ---")
        
        # Get buffer statistics
        buffer_stats = self.replay_buffer.get_statistics()
        print(f"Replay Buffer: {buffer_stats['total_experiences']} experiences "
              f"({buffer_stats['num_real']} real, {buffer_stats['num_synthetic']} synthetic)")
        
        # Get curriculum statistics
        curriculum_stats = self.curriculum_generator.get_statistics()
        print(f"Curriculum: {curriculum_stats['total_tasks_generated']} tasks generated, "
              f"current difficulty: {curriculum_stats['current_difficulty']:.2f}")
        
        # Get capability assessment
        assessment = curriculum_stats['capability_assessment']
        print(f"Agent Performance: {assessment['overall_success_rate']:.2%} success rate")
        print(f"Recommendation: {assessment['recommendation']}")
        print("-" * 50)
    
    def _save_checkpoint(self):
        """Save training checkpoint."""
        checkpoint_path = self.checkpoint_dir / f"checkpoint_iter_{self.iteration:04d}.pt"
        
        # Save components
        self.ppo_trainer.save_checkpoint(str(checkpoint_path))
        
        # Save replay buffer
        buffer_path = self.checkpoint_dir / f"buffer_iter_{self.iteration:04d}.pkl"
        self.replay_buffer.save_to_disk(str(buffer_path))
        
        # Save policy
        policy_path = self.checkpoint_dir / f"policy_iter_{self.iteration:04d}.json"
        self.policy.save(str(policy_path))
        
        print(f"Checkpoint saved at iteration {self.iteration + 1}")
    
    def _save_final_results(self):
        """Save final training results."""
        results_path = self.log_dir / f"training_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        results = {
            "config": self.config.to_dict(),
            "final_iteration": self.iteration,
            "total_episodes": self.total_episodes,
            "training_history": self.training_history,
            "final_buffer_stats": self.replay_buffer.get_statistics(),
            "final_curriculum_stats": self.curriculum_generator.get_statistics(),
            "final_ppo_stats": self.ppo_trainer.get_statistics()
        }
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Results saved to {results_path}")
