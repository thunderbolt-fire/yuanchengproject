import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import os
from src.prompt_loader import YamlPromptLoader
from src.llm_client import LLMClient
from src.config import LLMConfig


def main():
    cfg = LLMConfig()
    print(f"Provider: {cfg.provider}, Base URL: {os.getenv('OPENAI_BASE_URL') or cfg.qwen_base_url}")

    loader = YamlPromptLoader(os.path.join("prompts", "qwen_example.yaml"))
    messages = loader.build_messages(
        "greeting",
        {"name": "小王", "topic": "陰天轉晴"},
    )

    client = LLMClient()
    output = client.chat(messages)
    print("\nAssistant:\n", output)


if __name__ == "__main__":
    main()


