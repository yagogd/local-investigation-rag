"""OpenAI-compatible structured chat, including servers without JSON Schema mode."""
import json
import time

import httpx
from jsonschema import ValidationError, validate

from research_rag.backends.base import BackendError


class OpenAICompatibleClient:
    def __init__(self, base_url, api_key=None, *, timeout=180, max_tokens=1400, transport=None):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(base_url=base_url.rstrip('/') + '/', headers=headers, timeout=timeout, transport=transport)
        self.max_tokens = max_tokens

    def close(self):
        self._http.close()

    def models(self):
        try:
            response = self._http.get('models')
            response.raise_for_status()
            return [item['id'] for item in response.json()['data']]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise BackendError(f"Could not check generation endpoint: {exc}") from exc

    def _post(self, body):
        for attempt in range(3):
            try:
                response = self._http.post('chat/completions', json=body)
            except httpx.HTTPError as exc:
                raise BackendError(f"Could not reach generation endpoint: {exc}") from exc
            if (response.status_code == 429 or response.status_code >= 500) and attempt < 2:
                time.sleep(0.5 * (2 ** attempt))
                continue
            return response

    def chat(self, model, system, prompt, schema):
        body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "temperature": 0, "max_tokens": self.max_tokens,
                "response_format": {"type": "json_schema", "json_schema": {"name": "response", "schema": schema}}}
        response = self._post(body)
        if response.status_code in (400, 422) and any(term in response.text.lower() for term in ("schema", "response_format", "response format", "structured")):
            body['response_format'] = {"type": "json_object"}
            body['messages'][1]['content'] = prompt + "\nReturn a JSON object matching this schema:\n" + json.dumps(schema)
            response = self._post(body)
            fallback = True
        else:
            fallback = False
        for attempt in range(3):
            if response.is_error:
                raise BackendError(f"Generation endpoint returned HTTP {response.status_code}: {response.text[:500]}")
            try:
                data = json.loads(response.json()['choices'][0]['message']['content'])
                if not isinstance(data, dict):
                    raise ValueError('expected an object')
                validate(instance=data, schema=schema)
                return data
            except (ValueError, KeyError, IndexError, TypeError, ValidationError) as exc:
                if not fallback or attempt == 2:
                    raise BackendError(f"Generation endpoint returned an invalid structured answer: {exc}") from exc
                response = self._post(body)
        raise BackendError('Generation endpoint returned an invalid structured answer.')
