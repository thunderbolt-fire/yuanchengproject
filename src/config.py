import os
from dataclasses import dataclass
from dotenv import load_dotenv


load_dotenv()


@dataclass
class LLMConfig:
    provider: str = os.getenv("LLM_PROVIDER", "qwen")  # options: openai, qwen, custom
    # OpenAI-compatible settings
    api_key: str = os.getenv("OPENAI_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or ""
    base_url: str = os.getenv("OPENAI_BASE_URL", "")

    # Defaults for Qwen (OpenAI-compatible mode)
    qwen_base_url: str = os.getenv(
        "QWEN_COMPAT_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    # Default models (override per call if needed)
    chat_model: str = os.getenv("CHAT_MODEL", "qwen2.5-7b-instruct")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")
    embedding_dimensions: int = int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))
    embedding_encoding_format: str = os.getenv("EMBEDDING_ENCODING_FORMAT", "float")


def get_openai_client_config() -> tuple[str, str]:
    cfg = LLMConfig()
    if cfg.provider.lower() in ("qwen", "alibaba", "dashscope"):
        base = cfg.qwen_base_url
        key = os.getenv("DASHSCOPE_API_KEY", cfg.api_key)
        return key or "", base
    if cfg.provider.lower() == "openai":
        return (cfg.api_key or "", cfg.base_url or "")
    # custom provider via env
    return (cfg.api_key or "", cfg.base_url or "")


def get_persistence_dir() -> str:
    return os.getenv("CHROMA_PERSIST_DIR", os.path.join(os.getcwd(), "chroma"))


