"""Composition of Ollama embeddings and a configurable chat provider."""
from typing import Protocol

from research_rag.backends.ollama import OllamaClient
from research_rag.backends.openai_compat import OpenAICompatibleClient
from research_rag.config import get_generation_api_key


class ResearchClient(Protocol):
    def models(self) -> dict[str, str]: ...
    def embed(self, model: str, texts: list[str], *, cpu: bool = False) -> list[list[float]]: ...
    def chat(self, model: str, system: str, prompt: str, schema: dict) -> dict: ...


class CompositeClient:
    def __init__(self, ollama, chat):
        # ``ollama`` is the context manager; the object its ``__enter__`` returns
        # does the work (the real OllamaClient returns itself).
        self._ollama_cm, self.ollama = ollama, ollama
        self.chat_client = chat
        self._shared_chat = chat is ollama

    def __enter__(self):
        entered = self._ollama_cm.__enter__()
        self.ollama = entered if entered is not None else self._ollama_cm
        if self._shared_chat:
            self.chat_client = self.ollama
        return self

    def __exit__(self, *exc):
        try:
            if not self._shared_chat:
                self.chat_client.close()
        finally:
            self._ollama_cm.__exit__(*exc)

    def models(self):
        return self.ollama.models()

    def embed(self, model, texts, *, cpu=False):
        return self.ollama.embed(model, texts, cpu=cpu)

    def chat(self, model, system, prompt, schema):
        return self.chat_client.chat(model, system, prompt, schema)


def create_research_client(config, *, ollama_factory=None):
    ollama = (ollama_factory or OllamaClient)(config.backend_url)
    if config.generation_provider == 'ollama':
        return CompositeClient(ollama, ollama)
    try:
        chat = OpenAICompatibleClient(config.generation_base_url, get_generation_api_key(config),
                                      timeout=config.generation_timeout, max_tokens=config.generation_max_tokens)
    except Exception:
        ollama.__exit__(None, None, None)
        raise
    return CompositeClient(ollama, chat)
