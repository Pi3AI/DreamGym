#!/usr/bin/env python
"""
Quick demo of the DreamGym framework.

This script demonstrates the core functionality without requiring
full environment setup or LLM API access.
"""

from dreamgym.core.data_structures import State, Action, Task, TaskType
from dreamgym.core.config import DreamGymConfig
from dreamgym.models.reasoning_model import ReasoningExperienceModel
from dreamgym.models.replay_buffer import ExperienceReplayBuffer
from dreamgym.models.curriculum_generator import CurriculumTaskGenerator


def main():
    """Run a simple demonstration."""
    
    print("\n" + "=" * 70)
    print("DreamGym Framework Demo")
    print("=" * 70 + "\n")
    
    # Load default configuration
    print("1. Loading configuration...")
    config = DreamGymConfig()
    print(f"   - Environment: {config.environment.env_type}")
    print(f"   - Buffer capacity: {config.buffer.capacity}")
    print(f"   - Batch size: {config.rl.batch_size}")
    
    # Initialize components
    print("\n2. Initializing components...")
    
    # Reasoning model (mock mode - no LLM needed)
    reasoning_model = ReasoningExperienceModel(config.reasoning_model, llm_client=None)
    print("   ✓ Reasoning Experience Model initialized")
    
    # Replay buffer
    replay_buffer = ExperienceReplayBuffer(config.buffer)
    print("   ✓ Experience Replay Buffer initialized")
    
    # Curriculum generator
    curriculum_gen = CurriculumTaskGenerator(config.curriculum, TaskType.WEBARENA)
    print("   ✓ Curriculum Task Generator initialized")
    
    # Generate a sample task
    print("\n3. Generating sample tasks...")
    tasks = curriculum_gen.generate_tasks(num_tasks=3, llm_client=None)
    for i, task in enumerate(tasks, 1):
        print(f"   Task {i}: {task.description} (difficulty: {task.difficulty_level:.2f})")
    
    # Create a sample state and action
    print("\n4. Creating sample state and action...")
    state = State(
        observation="Agent is in the initial state",
        metadata={"location": "start"},
        timestep=0
    )
    print(f"   State: {state.observation}")
    
    action = Action(
        action="move_forward",
        metadata={"direction": "north"}
    )
    print(f"   Action: {action.action}")
    
    # Generate synthetic experience
    print("\n5. Generating synthetic experience...")
    task = tasks[0]
    experience = reasoning_model.generate_experience(
        state=state,
        action=action,
        task=task,
        episode_id="demo_001"
    )
    
    if experience:
        print(f"   ✓ Experience generated successfully")
        print(f"   - Next state: {experience.next_state.observation}")
        print(f"   - Reward: {experience.reward:.2f}")
        print(f"   - Done: {experience.done}")
        print(f"   - Quality score: {experience.quality_score:.2f}")
        print(f"   - Source: {experience.source.value}")
        
        # Add to buffer
        print("\n6. Adding experience to buffer...")
        success = replay_buffer.add_experience(experience)
        if success:
            print("   ✓ Experience added to buffer")
            stats = replay_buffer.get_statistics()
            print(f"   - Buffer size: {stats['total_experiences']}")
            print(f"   - Synthetic experiences: {stats['num_synthetic']}")
    else:
        print("   ✗ Failed to generate experience")
    
    # Sample from buffer
    print("\n7. Sampling from buffer...")
    if len(replay_buffer) > 0:
        sample = replay_buffer.sample(batch_size=1)
        if sample:
            print(f"   ✓ Sampled {len(sample)} experience(s)")
    else:
        print("   - Buffer is empty, skipping sampling")
    
    # Display curriculum statistics
    print("\n8. Curriculum statistics...")
    curriculum_stats = curriculum_gen.get_statistics()
    print(f"   - Tasks generated: {curriculum_stats['total_tasks_generated']}")
    print(f"   - Current difficulty: {curriculum_stats['current_difficulty']:.2f}")
    
    # Display reasoning model statistics
    print("\n9. Reasoning model statistics...")
    reasoning_stats = reasoning_model.get_statistics()
    print(f"   - Total generations: {reasoning_stats['total_generations']}")
    print(f"   - Total validations: {reasoning_stats['total_validations']}")
    
    print("\n" + "=" * 70)
    print("Demo Complete!")
    print("=" * 70)
    print("\nNext steps:")
    print("  - Customize configuration in configs/default.yaml")
    print("  - Run full training: python -m dreamgym.training.train")
    print("  - Check README.md for detailed instructions")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
