"""
Evaluation script for DreamGym.

This script evaluates trained policies on benchmark environments.
"""

import argparse
import sys
from pathlib import Path
import json

from dreamgym.core.config import DreamGymConfig
from dreamgym.training.policy import LLMPolicy


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate DreamGym Agent")
    
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to policy checkpoint"
    )
    
    parser.add_argument(
        "--env",
        type=str,
        choices=["webarena", "alfworld", "taubench"],
        help="Environment type"
    )
    
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=20,
        help="Number of evaluation episodes"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        help="Path to save evaluation results"
    )
    
    return parser.parse_args()


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Load configuration
    config = DreamGymConfig.from_yaml(args.config)
    
    print("\n" + "=" * 70)
    print("DreamGym Evaluation")
    print("=" * 70)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Environment: {args.env or config.environment.env_type}")
    print(f"Episodes: {args.num_episodes}")
    print("=" * 70 + "\n")
    
    # Load policy
    policy = LLMPolicy(config.policy_model)
    policy.load(args.checkpoint)
    
    # Run evaluation
    results = {
        "config": str(args.config),
        "checkpoint": args.checkpoint,
        "environment": args.env or config.environment.env_type,
        "num_episodes": args.num_episodes,
        "episodes": [],
        "summary": {}
    }
    
    print("Running evaluation...")
    # Evaluation loop would go here
    # For now, this is a placeholder
    
    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_path}")
    
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
