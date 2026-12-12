import json
from functools import partial

import httpx
import pytest

from research_rag.backends.base import BackendError
from research_rag.backends.client import create_research_client
from research_rag.backends.ollama import OllamaClient
from research_rag.backends.openai_compat import OpenAICompatibleClient
from research_rag.config import Config, load_config, save_config, save_secrets, get_generation_api_key

SCHEMA = {"type": "object", "properties": {"value": {"type": "integer"}}, "required": ["value"]}


def answer(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_structured_request_and_url():
    def handler(request):
        assert request.url.path == '/v1/chat/completions'
        assert request.headers['authorization'] == 'Bearer secret'
        body = json.loads(request.content)
        assert body['response_format']['json_schema']['schema'] == SCHEMA
        assert body['temperature'] == 0
        return answer('{"value":1}')
    client = OpenAICompatibleClient('http://server/v1', 'secret', transport=httpx.MockTransport(handler))
    assert client.chat('model', 'system', 'question', SCHEMA) == {'value': 1}
    client.close()


def test_fallback_validates_and_retries():
    requests = []
    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            return httpx.Response(400, text='unsupported response format')
        if len(requests) == 2:
            return answer('{"value":"wrong"}')
        return answer('{"value":2}')
    client = OpenAICompatibleClient('http://server/v1', transport=httpx.MockTransport(handler))
    assert client.chat('m', 's', 'p', SCHEMA) == {'value': 2}
    assert requests[1]['response_format'] == {'type': 'json_object'}
    assert '"required"' in requests[1]['messages'][1]['content']
    client.close()


def test_backoff_and_invalid_json(monkeypatch):
    sleeps, calls = [], []
    monkeypatch.setattr('research_rag.backends.openai_compat.time.sleep', sleeps.append)
    def handler(request):
        calls.append(request)
        return httpx.Response(429) if len(calls) == 1 else httpx.Response(503) if len(calls) == 2 else answer('bad')
    client = OpenAICompatibleClient('http://server/v1', transport=httpx.MockTransport(handler))
    with pytest.raises(BackendError, match='invalid structured answer'):
        client.chat('m', 's', 'p', SCHEMA)
    assert sleeps == [0.5, 1.0]
    client.close()


def test_config_and_factory_keep_embeddings_on_ollama(tmp_path, monkeypatch):
    config = Config(backend_type='ollama', backend_url='http://ollama', generation_provider='openai_compatible',
                    generation_model='draft', generation_audit_model='audit', generation_api_key_env='TEST_GENERATION_KEY')
    save_config(config, tmp_path)
    saved = load_config(tmp_path)
    assert saved == config
    save_secrets({'generation': {'api_key': 'file-key'}}, tmp_path)
    monkeypatch.setenv('TEST_GENERATION_KEY', 'env-key')
    assert get_generation_api_key(saved, tmp_path) == 'env-key'
    monkeypatch.delenv('TEST_GENERATION_KEY')
    assert get_generation_api_key(saved, tmp_path) == 'file-key'
    assert 'file-key' not in (tmp_path / '.research-rag' / 'config.toml').read_text()
    def handler(request):
        assert request.url.path == '/api/embed'
        return httpx.Response(200, json={'embeddings': [[1.0]]})
    with create_research_client(saved, ollama_factory=partial(OllamaClient, transport=httpx.MockTransport(handler))) as client:
        assert isinstance(client.chat_client, OpenAICompatibleClient)
        assert client.embed('embedding', ['text']) == [[1.0]]
    config.generation_provider = 'ollama'
    with create_research_client(config, ollama_factory=partial(OllamaClient, transport=httpx.MockTransport(handler))) as client:
        assert client.chat_client is client.ollama
