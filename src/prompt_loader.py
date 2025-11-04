import yaml
from string import Template
from typing import Any, Dict, List


class YamlPromptLoader:
    def __init__(self, yaml_path: str):
        with open(yaml_path, "r", encoding="utf-8") as f:
            self._data = yaml.safe_load(f) or {}

    def list_prompts(self) -> List[str]:
        return list((self._data or {}).keys())

    def build_messages(self, name: str, variables: Dict[str, Any] | None = None) -> List[Dict[str, str]]:
        variables = variables or {}
        prompt_def = self._data.get(name)
        if not prompt_def:
            raise ValueError(f"Prompt '{name}' not found in YAML file")
        messages: List[Dict[str, str]] = []
        for m in prompt_def.get("messages", []):
            role = m.get("role")
            content_tpl = m.get("content", "")
            # Use Template for simple ${var} interpolation (safer than .format)
            content = Template(content_tpl).safe_substitute(**variables)
            messages.append({"role": role, "content": content})
        return messages


