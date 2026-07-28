from typing import Dict, Any

from app.agent.state import TaskStep, create_task_step


class BaseAgentNode:
    def _create_step(self, agent_name: str, status: str,
                     input_data: Dict[str, Any], output_data: Dict[str, Any],
                     step_id: int) -> TaskStep:
        return create_task_step(
            step_id=f"step_{step_id}",
            agent_name=agent_name,
            status=status,
            input_data=input_data,
            output_data=output_data
        )