from typing import List, Dict, Optional, Any, Iterator
from openai import OpenAI
from .config import get_openai_client_config, LLMConfig


class LLMClient:
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        key, base = get_openai_client_config()
        self._api_key = api_key or key
        self._base_url = base_url or base or None
        self._client = OpenAI(api_key=self._api_key, base_url=self._base_url)
        self._cfg = LLMConfig()

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        stream: bool = False,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Any:
        model_to_use = model or self._cfg.chat_model
        # ModelScope/Qwen rule: enable_thinking must be False for non-streaming
        if not stream:
            # ModelScope requires explicitly setting enable_thinking=False for non-streaming
            eb: Dict[str, Any] = {"enable_thinking": False}
            if extra_body:
                eb.update(extra_body)
                eb["enable_thinking"] = False
            resp = self._client.chat.completions.create(
                model=model_to_use,
                messages=messages,
                temperature=temperature,
                extra_body=eb,
            )
            return resp.choices[0].message.content or ""
        # streaming path
        eb_stream: Dict[str, Any] = dict(extra_body) if extra_body else {"enable_thinking": True}
        return self._client.chat.completions.create(
            model=model_to_use,
            messages=messages,
            temperature=temperature,
            stream=True,
            extra_body=eb_stream,
        )

    def embed(
        self,
        texts: List[str],
        model: Optional[str] = None,
        dimensions: Optional[int] = None,
        encoding_format: Optional[str] = None,
    ) -> List[List[float]]:
        model_to_use = model or self._cfg.embedding_model
        dims = dimensions if dimensions is not None else self._cfg.embedding_dimensions
        enc = encoding_format if encoding_format is not None else self._cfg.embedding_encoding_format
        resp = self._client.embeddings.create(
            model=model_to_use,
            input=texts,
            dimensions=dims,
            encoding_format=enc,
        )
        return [d.embedding for d in resp.data]


