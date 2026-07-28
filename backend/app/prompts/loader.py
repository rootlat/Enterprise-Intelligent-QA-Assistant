import os
import yaml
from typing import Dict, Any, Optional


class PromptLoader:
    def __init__(self, prompts_dir: Optional[str] = None):
        if prompts_dir is None:
            prompts_dir = os.path.join(os.path.dirname(__file__))
        self.prompts_dir = prompts_dir
        self._loaded_prompts: Dict[str, Dict[str, Any]] = {}

    def load_prompt(self, agent_name: str) -> Dict[str, Any]:
        if agent_name in self._loaded_prompts:
            return self._loaded_prompts[agent_name]

        file_path = os.path.join(self.prompts_dir, f"{agent_name}.yaml")

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"提示词文件不存在: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            prompt_data = yaml.safe_load(f)

        self._loaded_prompts[agent_name] = prompt_data
        return prompt_data

    def get_system_prompt(self, agent_name: str, prompt_key: str) -> str:
        prompt_data = self.load_prompt(agent_name)
        return prompt_data.get(prompt_key, {}).get("system", "")

    def get_human_prompt(self, agent_name: str, prompt_key: str) -> str:
        prompt_data = self.load_prompt(agent_name)
        return prompt_data.get(prompt_key, {}).get("human", "")

    def get_prompt_pair(self, agent_name: str, prompt_key: str) -> tuple:
        prompt_data = self.load_prompt(agent_name)
        prompt = prompt_data.get(prompt_key, {})
        return prompt.get("system", ""), prompt.get("human", "")

    def reload(self):
        self._loaded_prompts.clear()


prompt_loader = PromptLoader()