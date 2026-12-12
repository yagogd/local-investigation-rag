"""Client for the Ollama embedding and structured chat APIs."""

import json
import math

import httpx

from research_rag.backends.base import BackendError

CHAT_CONTEXT_TOKENS = 6144
CHAT_OUTPUT_TOKENS = 1400


class OllamaClient:
    def __init__(self, base_url: str, transport: httpx.BaseTransport | None = None):
        self._http = httpx.Client(base_url=base_url, timeout=180, transport=transport)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._http.close()

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = self._http.request(method, path, **kwargs)
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as exc:
            raise BackendError(f"Ollama {path}: {exc.response.text}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise BackendError(f"Could not use Ollama at {self._http.base_url}: {exc}") from exc
        if not isinstance(payload, dict):
            raise BackendError(f"Ollama returned an invalid response for {path}.")
        return payload

    def models(self) -> dict[str, str]:
        return {
            entry["name"]: entry["digest"]
            for entry in self._request("GET", "/api/tags").get("models", [])
        }

    def embed(self, model: str, texts: list[str], *, cpu: bool = False) -> list[list[float]]:
        body = {"model": model, "input": texts}
        if cpu:
            body["options"] = {"num_gpu": 0}
        payload = self._request("POST", "/api/embed", json=body)
        vectors = payload.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise BackendError("Ollama returned an unexpected number of embeddings.")
        if not vectors:
            return []
        size = len(vectors[0]) if isinstance(vectors[0], list) else 0
        if not size or any(
            not isinstance(vector, list)
            or len(vector) != size
            or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in vector)
            for vector in vectors
        ):
            raise BackendError("Ollama returned invalid embedding vectors.")
        return vectors

    def chat(self, model: str, system: str, prompt: str, schema: dict) -> dict:
        payload = self._request("POST", "/api/chat", json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "format": schema,
            "options": {"temperature": 0, "num_ctx": CHAT_CONTEXT_TOKENS, "num_predict": CHAT_OUTPUT_TOKENS},
        })
        try:
            result = json.loads(payload["message"]["content"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BackendError("Ollama returned an invalid structured answer.") from exc
        if not isinstance(result, dict):
            raise BackendError("Ollama returned an invalid structured answer.")
        return result
