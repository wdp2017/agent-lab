
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import APITimeoutError

from llm_client import LLMClient, LLMError


def _timeout_error():
    return APITimeoutError(request=httpx.Request("POST", "https://example.com"))


def _ok_response(text="你好"):
    fake_resp = MagicMock()
    fake_resp.choices[0].message.content = text
    fake_resp.usage.prompt_tokens = 1
    fake_resp.usage.completion_tokens = 2
    fake_resp.usage.total_tokens = 3
    return fake_resp


def test_chat_returns_text():
    client = LLMClient(api_key="test-key", base_url="https://example.com", max_retries=0)
    fake_resp = MagicMock()
    fake_resp.choices[0].message.content = "你好"
    fake_resp.usage.prompt_tokens = 1
    fake_resp.usage.completion_tokens = 2
    fake_resp.usage.total_tokens = 3

    with patch.object(client.client.chat.completions, "create", return_value=fake_resp):
        result = client.chat([{"role": "user", "content": "hi"}])

    assert result.text == "你好"
    assert result.attempts == 1
    assert result.usage["total_tokens"] == 3


def test_timeout_is_retried_then_fails():
    client = LLMClient(api_key="test-key", base_url="https://example.com", max_retries=2)
    with patch("llm_client.time.sleep"):
        with patch.object(
            client.client.chat.completions,
            "create",
            side_effect=_timeout_error(),
        ) as mock_create:
            with pytest.raises(LLMError) as excinfo:
                client.chat([{"role": "user", "content": "hi"}])

    assert excinfo.value.error_type == "timeout"
    assert mock_create.call_count == 3


def test_timeout_then_success_counts_attempts():
    client = LLMClient(api_key="test-key", base_url="https://example.com", max_retries=2)
    with patch("llm_client.time.sleep"):
        with patch.object(
            client.client.chat.completions,
            "create",
            side_effect=[_timeout_error(), _ok_response("重试成功")],
        ) as mock_create:
            result = client.chat([{"role": "user", "content": "hi"}])

    assert result.text == "重试成功"
    assert result.attempts == 2
    assert mock_create.call_count == 2


def test_empty_response_is_not_retried():
    client = LLMClient(api_key="test-key", base_url="https://example.com", max_retries=2)
    with patch.object(
        client.client.chat.completions,
        "create",
        return_value=_ok_response(""),
    ) as mock_create:
        with pytest.raises(LLMError) as excinfo:
            client.chat([{"role": "user", "content": "hi"}])

    assert excinfo.value.error_type == "empty_response"
    assert mock_create.call_count == 1