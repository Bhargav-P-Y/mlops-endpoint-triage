from typing import Any, Dict, Tuple
from models import MLOpsAction, MLOpsObservation, MLOpsReward, MLOpsState

class MLOpsEnvironment:
    """The core OpenEnv implementation for the MLOps Triage simulation."""
    def __init__(self):
        self._state = MLOpsState()

    def reset(self, task_id: int = 1) -> MLOpsObservation:
        self._state = MLOpsState(task_id=task_id)
        return MLOpsObservation(
            task_objective=f"Task {task_id}: Fix the broken deployment.",
            system_instructions="Output ONLY valid JSON matching the MLOpsAction schema.",
            terminal_output="Workspace initialized. Type 'list_directory' to begin.",
            last_command_status="Success"
        )

    def step(self, action: MLOpsAction) -> Tuple[MLOpsObservation, MLOpsReward, bool, Dict[str, Any]]:
        obs = MLOpsObservation(
            task_objective=f"Task {self._state.task_id}: Fix the broken deployment.",
            system_instructions="Output ONLY valid JSON matching the MLOpsAction schema.",
            terminal_output=f"Executed: {action.command}",
            last_command_status="Success"
        )
        reward = MLOpsReward(value=0.0, reason="Placeholder reward.")
        done = False
        return obs, reward, done, self._state.model_dump()

    def state(self) -> MLOpsState:
        return self._state
