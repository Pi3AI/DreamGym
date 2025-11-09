"""
Reasoning Experience Model for DreamGym.

This module implements the reasoning-based experience model that generates
state transitions and reward signals through step-by-step reasoning,
replacing expensive real environment rollouts.
"""

from typing import Dict, Any, Optional, Tuple
import json
from dreamgym.core.data_structures import State, Action, Experience, Task, SourceType
from dreamgym.core.config import ReasoningModelConfig
from datetime import datetime


class ReasoningExperienceModel:
    """
    Reasoning-based experience model that synthesizes state transitions.
    
    Uses large language models with chain-of-thought reasoning to predict
    next states and rewards given current state and action.
    """
    
    def __init__(self, config: ReasoningModelConfig, llm_client: Optional[Any] = None):
        """
        Initialize the reasoning experience model.
        
        Args:
            config: Configuration for the reasoning model
            llm_client: Optional LLM client (OpenAI, Anthropic, etc.)
        """
        self.config = config
        self.llm_client = llm_client
        self.validation_count = 0
        self.generation_count = 0
        
    def generate_experience(
        self,
        state: State,
        action: Action,
        task: Task,
        episode_id: str = ""
    ) -> Optional[Experience]:
        """
        Generate a synthetic experience through reasoning.
        
        Args:
            state: Current state
            action: Action to take
            task: The task being performed
            episode_id: Episode identifier
            
        Returns:
            Synthesized Experience or None if generation fails
        """
        self.generation_count += 1
        
        # Try to generate valid experience with retries
        for attempt in range(self.config.max_retries + 1):
            try:
                # Generate reasoning chain and next state
                reasoning_result = self._perform_reasoning(state, action, task)
                
                if reasoning_result is None:
                    continue
                
                next_state, reward, done, reasoning_chain = reasoning_result
                
                # Validate the transition
                if self.config.use_chain_of_thought:
                    is_valid, quality_score = self._validate_transition(
                        state, action, next_state, reasoning_chain
                    )
                else:
                    is_valid, quality_score = True, 1.0
                
                if is_valid:
                    # Create and return the experience
                    experience = Experience(
                        state=state,
                        action=action,
                        next_state=next_state,
                        reward=reward,
                        done=done,
                        source=SourceType.SYNTHETIC,
                        quality_score=quality_score,
                        task_id=task.task_id,
                        episode_id=episode_id,
                        timestamp=datetime.now(),
                        reasoning_chain=reasoning_chain,
                        metadata={"attempt": attempt}
                    )
                    return experience
                    
            except Exception as e:
                if attempt == self.config.max_retries:
                    print(f"Failed to generate experience after {self.config.max_retries} retries: {e}")
                    return None
                continue
        
        return None
    
    def _perform_reasoning(
        self,
        state: State,
        action: Action,
        task: Task
    ) -> Optional[Tuple[State, float, bool, str]]:
        """
        Perform chain-of-thought reasoning to predict next state.
        
        Args:
            state: Current state
            action: Action to take
            task: Task being performed
            
        Returns:
            Tuple of (next_state, reward, done, reasoning_chain) or None
        """
        # Build the reasoning prompt
        prompt = self._build_reasoning_prompt(state, action, task)
        
        # Query the LLM
        response = self._query_llm(prompt)
        
        if response is None:
            return None
        
        # Parse the response
        try:
            parsed = self._parse_reasoning_response(response, state)
            return parsed
        except Exception as e:
            print(f"Failed to parse reasoning response: {e}")
            return None
    
    def _build_reasoning_prompt(self, state: State, action: Action, task: Task) -> str:
        """
        Build the prompt for reasoning about state transitions.
        
        Args:
            state: Current state
            action: Action to take
            task: Task context
            
        Returns:
            Prompt string
        """
        prompt = f"""You are simulating an agent in a task environment. Your goal is to predict the next state and reward after the agent takes an action.

Task: {task.description}
Task Type: {task.task_type.value}
Success Criteria: {json.dumps(task.success_criteria)}

Current State:
{json.dumps(state.to_dict(), indent=2)}

Action Taken:
{json.dumps(action.to_dict(), indent=2)}

Please provide a step-by-step reasoning about what happens when this action is executed, then predict:
1. The next state
2. The reward (numeric value)
3. Whether the episode is done (true/false)

Format your response as JSON:
{{
    "reasoning": "step-by-step explanation of what happens",
    "next_state": {{
        "observation": <updated observation>,
        "metadata": {{}},
        "timestep": {state.timestep + 1}
    }},
    "reward": <numeric reward value>,
    "done": <true or false>
}}
"""
        return prompt
    
    def _query_llm(self, prompt: str) -> Optional[str]:
        """
        Query the LLM with the given prompt.
        
        Args:
            prompt: The prompt string
            
        Returns:
            LLM response or None if query fails
        """
        if self.llm_client is None:
            # Fallback: return a mock response for testing
            return self._mock_llm_response(prompt)
        
        try:
            # Use the configured LLM client
            # This is a generic interface - specific implementations would use
            # OpenAI, Anthropic, or other APIs
            response = self.llm_client.generate(
                prompt=prompt,
                temperature=self.config.model.temperature,
                max_tokens=self.config.model.max_tokens
            )
            return response
        except Exception as e:
            print(f"LLM query failed: {e}")
            return None
    
    def _mock_llm_response(self, prompt: str) -> str:
        """
        Generate a mock LLM response for testing.
        
        Args:
            prompt: The prompt (not used in mock)
            
        Returns:
            Mock JSON response
        """
        # This is a simple mock for testing without actual LLM
        mock_response = {
            "reasoning": "The action is executed. The state transitions accordingly.",
            "next_state": {
                "observation": "Updated observation based on action",
                "metadata": {},
                "timestep": 1
            },
            "reward": 0.5,
            "done": False
        }
        return json.dumps(mock_response)
    
    def _parse_reasoning_response(
        self,
        response: str,
        current_state: State
    ) -> Tuple[State, float, bool, str]:
        """
        Parse the LLM reasoning response.
        
        Args:
            response: Raw LLM response
            current_state: Current state for reference
            
        Returns:
            Tuple of (next_state, reward, done, reasoning_chain)
        """
        # Try to extract JSON from the response
        try:
            # Handle case where response might have markdown code blocks
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                json_str = response.split("```")[1].split("```")[0].strip()
            else:
                json_str = response.strip()
            
            data = json.loads(json_str)
            
            # Extract components
            reasoning_chain = data.get("reasoning", "")
            next_state_data = data.get("next_state", {})
            reward = float(data.get("reward", 0.0))
            done = bool(data.get("done", False))
            
            # Create next state
            next_state = State(
                observation=next_state_data.get("observation", current_state.observation),
                metadata=next_state_data.get("metadata", {}),
                timestep=current_state.timestep + 1
            )
            
            return next_state, reward, done, reasoning_chain
            
        except Exception as e:
            raise ValueError(f"Failed to parse reasoning response: {e}\nResponse: {response}")
    
    def _validate_transition(
        self,
        state: State,
        action: Action,
        next_state: State,
        reasoning: str
    ) -> Tuple[bool, float]:
        """
        Validate the synthesized state transition.
        
        Args:
            state: Starting state
            action: Action taken
            next_state: Predicted next state
            reasoning: Reasoning chain
            
        Returns:
            Tuple of (is_valid, quality_score)
        """
        self.validation_count += 1
        
        # Basic validation checks
        quality_score = 1.0
        
        # Check 1: Next state should have incremented timestep
        if next_state.timestep != state.timestep + 1:
            quality_score *= 0.8
        
        # Check 2: Reasoning should be non-empty
        if not reasoning or len(reasoning) < 10:
            quality_score *= 0.7
        
        # Check 3: Next state observation should be different (in most cases)
        # This is a heuristic - might not always apply
        if next_state.observation == state.observation:
            quality_score *= 0.9
        
        # Check if quality meets threshold
        is_valid = quality_score >= self.config.validation_threshold
        
        return is_valid, quality_score
    
    def batch_generate_experiences(
        self,
        states: list[State],
        actions: list[Action],
        tasks: list[Task],
        episode_ids: Optional[list[str]] = None
    ) -> list[Optional[Experience]]:
        """
        Generate multiple experiences in batch.
        
        Args:
            states: List of states
            actions: List of actions
            tasks: List of tasks
            episode_ids: Optional list of episode IDs
            
        Returns:
            List of experiences (some may be None if generation failed)
        """
        if episode_ids is None:
            episode_ids = [""] * len(states)
        
        experiences = []
        for state, action, task, episode_id in zip(states, actions, tasks, episode_ids):
            exp = self.generate_experience(state, action, task, episode_id)
            experiences.append(exp)
        
        return experiences
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the reasoning model's performance.
        
        Returns:
            Dictionary of statistics
        """
        return {
            "total_generations": self.generation_count,
            "total_validations": self.validation_count,
            "config": self.config.to_dict() if hasattr(self.config, 'to_dict') else str(self.config)
        }
