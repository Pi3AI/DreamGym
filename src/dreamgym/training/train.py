"""
Training script for DreamGym.

This is the main entry point for training the DreamGym system.
"""

import argparse
import sys
from pathlib import Path

from dreamgym.core.config import DreamGymConfig
from dreamgym.training.trainer import DreamGymTrainer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train DreamGym Agent")
    
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--env",
        type=str,
        choices=["webarena", "alfworld", "taubench"],
        help="Environment type (overrides config)"
    )
    
    parser.add_argument(
        "--num-iterations",
        type=int,
        help="Number of training iterations (overrides config)"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Batch size for training (overrides config)"
    )
    
    parser.add_argument(
        "--use-wandb",
        action="store_true",
        help="Enable Weights & Biases logging"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed (overrides config)"
    )
    
    parser.add_argument(
        "--checkpoint",
        type=str,
        help="Path to checkpoint to resume from"
    )
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    # Load configuration
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Configuration file not found: {config_path}")
        sys.exit(1)
    
    config = DreamGymConfig.from_yaml(str(config_path))
    
    # Override with command line arguments
    if args.env:
        config.environment.env_type = args.env
    
    if args.num_iterations:
        config.training.num_iterations = args.num_iterations
    
    if args.batch_size:
        config.rl.batch_size = args.batch_size
    
    if args.use_wandb:
        config.training.use_wandb = True
    
    if args.seed:
        config.training.seed = args.seed
    
    # Set random seeds
    import random
    import numpy as np
    import torch
    
    random.seed(config.training.seed)
    np.random.seed(config.training.seed)
    torch.manual_seed(config.training.seed)
    
    print("\n" + "=" * 70)
    print("DreamGym Training")
    print("=" * 70)
    print(f"Configuration: {config_path}")
    print(f"Environment: {config.environment.env_type}")
    print(f"Iterations: {config.training.num_iterations}")
    print(f"Seed: {config.training.seed}")
    print("=" * 70 + "\n")
    
    # Initialize trainer
    # Note: LLM client would be initialized here with API keys
    # For now, trainer will work in mock mode
    trainer = DreamGymTrainer(
        config=config,
        environment=None,  # Would initialize based on config.environment.env_type
        llm_client=None    # Would initialize with API keys
    )
    
    # Load checkpoint if provided
    if args.checkpoint:
        print(f"Loading checkpoint: {args.checkpoint}")
        # trainer.load_checkpoint(args.checkpoint)
    
    # Start training
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print("Saving checkpoint...")
        trainer._save_checkpoint()
        sys.exit(0)
    except Exception as e:
        print(f"\n\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
