"""
Curriculum Task Generator for DreamGym.

This module implements the adaptive curriculum learning system that generates
new tasks at appropriate difficulty levels based on agent performance.
"""

from typing import List, Dict, Any, Optional
import numpy as np
from collections import deque
import json

from dreamgym.core.data_structures import Task, TaskType, Episode
from dreamgym.core.config import CurriculumConfig


class TaskPerformanceTracker:
    """Tracks agent performance on tasks."""
    
    def __init__(self, window_size: int = 20):
        """
        Initialize the performance tracker.
        
        Args:
            window_size: Number of recent episodes to consider
        """
        self.window_size = window_size
        self.task_performance: Dict[str, deque] = {}
        self.task_attempts: Dict[str, int] = {}
    
    def record_episode(self, task_id: str, success: bool, reward: float):
        """
        Record an episode result.
        
        Args:
            task_id: Task identifier
            success: Whether the task was successful
            reward: Total reward achieved
        """
        if task_id not in self.task_performance:
            self.task_performance[task_id] = deque(maxlen=self.window_size)
            self.task_attempts[task_id] = 0
        
        self.task_performance[task_id].append({
            "success": success,
            "reward": reward
        })
        self.task_attempts[task_id] += 1
    
    def get_success_rate(self, task_id: str) -> float:
        """
        Get the success rate for a task.
        
        Args:
            task_id: Task identifier
            
        Returns:
            Success rate (0-1)
        """
        if task_id not in self.task_performance or len(self.task_performance[task_id]) == 0:
            return 0.0
        
        successes = sum(1 for ep in self.task_performance[task_id] if ep["success"])
        return successes / len(self.task_performance[task_id])
    
    def get_average_reward(self, task_id: str) -> float:
        """
        Get the average reward for a task.
        
        Args:
            task_id: Task identifier
            
        Returns:
            Average reward
        """
        if task_id not in self.task_performance or len(self.task_performance[task_id]) == 0:
            return 0.0
        
        total_reward = sum(ep["reward"] for ep in self.task_performance[task_id])
        return total_reward / len(self.task_performance[task_id])


class CurriculumTaskGenerator:
    """
    Adaptive curriculum task generator.
    
    Generates new tasks that appropriately challenge the current agent policy,
    enabling effective online curriculum learning.
    """
    
    def __init__(self, config: CurriculumConfig, task_type: TaskType = TaskType.WEBARENA):
        """
        Initialize the curriculum generator.
        
        Args:
            config: Curriculum configuration
            task_type: Type of tasks to generate
        """
        self.config = config
        self.task_type = task_type
        self.performance_tracker = TaskPerformanceTracker(config.evaluation_window)
        
        self.current_difficulty = config.min_difficulty
        self.task_pool: List[Task] = []
        self.task_templates: List[Dict[str, Any]] = []
        self.generation_count = 0
    
    def update_performance(self, episode: Episode):
        """
        Update performance tracking with a completed episode.
        
        Args:
            episode: Completed episode
        """
        self.performance_tracker.record_episode(
            task_id=episode.task.task_id,
            success=episode.success,
            reward=episode.total_reward
        )
    
    def assess_agent_capability(self) -> Dict[str, Any]:
        """
        Assess the current agent's capability.
        
        Returns:
            Dictionary with capability assessment
        """
        if len(self.task_pool) == 0:
            return {
                "overall_success_rate": 0.0,
                "difficulty_level": self.current_difficulty,
                "recommendation": "generate_initial_tasks"
            }
        
        # Calculate overall performance
        recent_tasks = self.task_pool[-self.config.evaluation_window:]
        success_rates = [
            self.performance_tracker.get_success_rate(task.task_id)
            for task in recent_tasks
        ]
        
        overall_success_rate = np.mean(success_rates) if success_rates else 0.0
        
        # Determine recommendation
        if overall_success_rate > self.config.success_threshold:
            recommendation = "increase_difficulty"
        elif overall_success_rate < 0.3:
            recommendation = "decrease_difficulty"
        else:
            recommendation = "maintain_difficulty"
        
        return {
            "overall_success_rate": overall_success_rate,
            "difficulty_level": self.current_difficulty,
            "recommendation": recommendation,
            "num_tasks_evaluated": len(recent_tasks)
        }
    
    def generate_tasks(self, num_tasks: int, llm_client: Optional[Any] = None) -> List[Task]:
        """
        Generate new tasks based on current agent capability.
        
        Args:
            num_tasks: Number of tasks to generate
            llm_client: Optional LLM client for task generation
            
        Returns:
            List of generated tasks
        """
        # Assess current capability
        assessment = self.assess_agent_capability()
        
        # Adjust difficulty based on assessment
        if assessment["recommendation"] == "increase_difficulty":
            self.current_difficulty = min(
                self.config.max_difficulty,
                self.current_difficulty + self.config.difficulty_increment
            )
        elif assessment["recommendation"] == "decrease_difficulty":
            self.current_difficulty = max(
                self.config.min_difficulty,
                self.current_difficulty - self.config.difficulty_increment
            )
        
        # Generate tasks
        new_tasks = []
        for i in range(num_tasks):
            task = self._generate_single_task(
                difficulty=self.current_difficulty,
                llm_client=llm_client
            )
            if task:
                new_tasks.append(task)
                self.task_pool.append(task)
        
        self.generation_count += len(new_tasks)
        
        return new_tasks
    
    def _generate_single_task(
        self,
        difficulty: float,
        llm_client: Optional[Any] = None
    ) -> Optional[Task]:
        """
        Generate a single task at the specified difficulty.
        
        Args:
            difficulty: Target difficulty level (0-1)
            llm_client: Optional LLM client for generation
            
        Returns:
            Generated task or None
        """
        if llm_client is not None:
            # Use LLM to generate task
            task = self._llm_generate_task(difficulty, llm_client)
        else:
            # Use template-based generation
            task = self._template_generate_task(difficulty)
        
        return task
    
    def _llm_generate_task(self, difficulty: float, llm_client: Any) -> Optional[Task]:
        """
        Generate a task using LLM.
        
        Args:
            difficulty: Target difficulty
            llm_client: LLM client
            
        Returns:
            Generated task or None
        """
        prompt = self._build_task_generation_prompt(difficulty)
        
        try:
            response = llm_client.generate(prompt=prompt, temperature=0.8, max_tokens=512)
            task = self._parse_task_response(response, difficulty)
            return task
        except Exception as e:
            print(f"LLM task generation failed: {e}")
            return None
    
    def _build_task_generation_prompt(self, difficulty: float) -> str:
        """
        Build prompt for task generation.
        
        Args:
            difficulty: Target difficulty
            
        Returns:
            Prompt string
        """
        prompt = f"""Generate a task for an agent in a {self.task_type.value} environment.

Target difficulty level: {difficulty:.2f} (0=easy, 1=hard)

Please create a task description with:
1. A clear objective
2. Success criteria
3. Any constraints or limitations

Format your response as JSON:
{{
    "description": "task description",
    "success_criteria": {{
        "metric": "description of success metric"
    }},
    "constraints": ["constraint1", "constraint2"]
}}
"""
        return prompt
    
    def _template_generate_task(self, difficulty: float) -> Task:
        """
        Generate a task using templates.
        
        Args:
            difficulty: Target difficulty
            
        Returns:
            Generated task
        """
        # Simple template-based generation
        task_id = f"task_{self.task_type.value}_{self.generation_count:04d}"
        
        # Adjust complexity based on difficulty
        if difficulty < 0.3:
            complexity = "simple"
        elif difficulty < 0.7:
            complexity = "moderate"
        else:
            complexity = "complex"
        
        description = f"A {complexity} {self.task_type.value} task (difficulty: {difficulty:.2f})"
        
        task = Task(
            task_id=task_id,
            description=description,
            task_type=self.task_type,
            difficulty_level=difficulty,
            success_criteria={"completion": True},
            constraints=[],
            dependencies=[],
            metadata={"generated_by": "template", "complexity": complexity}
        )
        
        return task
    
    def _parse_task_response(self, response: str, difficulty: float) -> Task:
        """
        Parse LLM response into a Task object.
        
        Args:
            response: LLM response
            difficulty: Target difficulty
            
        Returns:
            Parsed task
        """
        try:
            # Extract JSON from response
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                json_str = response.split("```")[1].split("```")[0].strip()
            else:
                json_str = response.strip()
            
            data = json.loads(json_str)
            
            task_id = f"task_{self.task_type.value}_{self.generation_count:04d}"
            
            task = Task(
                task_id=task_id,
                description=data.get("description", "Generated task"),
                task_type=self.task_type,
                difficulty_level=difficulty,
                success_criteria=data.get("success_criteria", {}),
                constraints=data.get("constraints", []),
                dependencies=[],
                metadata={"generated_by": "llm"}
            )
            
            return task
            
        except Exception as e:
            print(f"Failed to parse task response: {e}")
            # Fallback to template
            return self._template_generate_task(difficulty)
    
    def validate_task(self, task: Task) -> bool:
        """
        Validate a generated task.
        
        Args:
            task: Task to validate
            
        Returns:
            True if valid, False otherwise
        """
        # Basic validation checks
        if not task.description or len(task.description) < 10:
            return False
        
        if task.difficulty_level < 0 or task.difficulty_level > 1:
            return False
        
        if not task.success_criteria:
            return False
        
        return True
    
    def get_task_pool(self) -> List[Task]:
        """
        Get the current task pool.
        
        Returns:
            List of tasks
        """
        return self.task_pool.copy()
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get curriculum generator statistics.
        
        Returns:
            Statistics dictionary
        """
        return {
            "total_tasks_generated": self.generation_count,
            "current_difficulty": self.current_difficulty,
            "task_pool_size": len(self.task_pool),
            "capability_assessment": self.assess_agent_capability()
        }
    
    def load_task_templates(self, templates_path: str):
        """
        Load task templates from file.
        
        Args:
            templates_path: Path to templates file (JSON)
        """
        try:
            with open(templates_path, 'r') as f:
                self.task_templates = json.load(f)
            print(f"Loaded {len(self.task_templates)} task templates")
        except Exception as e:
            print(f"Failed to load task templates: {e}")
