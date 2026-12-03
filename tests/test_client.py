"""Tests for the ExaForge async inference client."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import respx

from exaforge.client import ChatRequest, ChatResponse, InferenceClient
from exaforge.config import ClientConfig
from exaforge.endpoints import Endpoint, EndpointPool


def _pool(urls: list[str] | None = None) -> EndpointPool:
    urls = urls or ["http://node1:8000"]
    eps = [Endpoint(url=u, healthy=True) for u in urls]
    return EndpointPool(eps, strategy="round_robin")


def _config(**kwargs) -> ClientConfig:
    defaults = {
        "max_concurrent_requests": 10,
        "timeout": 5.0,
        "max_retries": 1,
        "retry_backoff": 0.01,
    }
    defaults.update(kwargs)
    return ClientConfig(**defaults)


def _chat_ok(content: str = "Hello!") -> dict:
    return {
        "choices": [{"message": {"content": content}}],
    }


class TestInferenceClient:
    @pytest.mark.asyncio
    @respx.mock
    async def test_generate_success(self) -> None:
        route = respx.post("http://node1:8000/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat_ok("world"))
        )
        client = InferenceClient(_pool(), _config())
        try:
            req = ChatRequest(messages=[{"role": "user", "content": "hi"}])
            resp = await client.generate(req)
            assert resp.success
            assert resp.text == "world"
            assert resp.endpoint_url == "http://node1:8000"
            assert resp.latency > 0
        finally:
            await client.close()

    @pytest.mark.asyncio
    @respx.mock
    async def test_generate_http_error_retries(self) -> None:
        route = respx.post("http://node1:8000/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(500, text="Internal error"),
                httpx.Response(200, json=_chat_ok("ok")),
            ]
        )
        client = InferenceClient(_pool(), _config(max_retries=2))
        try:
            req = ChatRequest(messages=[{"role": "user", "content": "hi"}])
            resp = await client.generate(req)
            assert resp.success
            assert resp.text == "ok"
        finally:
            await client.close()

    @pytest.mark.asyncio
    @respx.mock
    async def test_generate_all_retries_fail(self) -> None:
        route = respx.post("http://node1:8000/v1/chat/completions").mock(
            return_value=httpx.Response(500, text="error")
        )
        client = InferenceClient(_pool(), _config(max_retries=1))
        try:
            req = ChatRequest(messages=[{"role": "user", "content": "hi"}])
            resp = await client.generate(req)
            assert not resp.success
            assert "attempts failed" in resp.error
        finally:
            await client.close()

    @pytest.mark.asyncio
    @respx.mock
    async def test_generate_batch(self) -> None:
        respx.post("http://node1:8000/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat_ok("batch"))
        )
        client = InferenceClient(_pool(), _config())
        try:
            reqs = [
                ChatRequest(messages=[{"role": "user", "content": f"q{i}"}])
                for i in range(5)
            ]
            resps = await client.generate_batch(reqs)
            assert len(resps) == 5
            assert all(r.success for r in resps)
        finally:
            await client.close()

    @pytest.mark.asyncio
    @respx.mock
    async def test_concurrency_limited(self) -> None:
        """Verify the semaphore limits concurrent requests."""
        active = 0
        max_active = 0

        async def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.01)
            active -= 1
            return httpx.Response(200, json=_chat_ok("ok"))

        respx.post("http://node1:8000/v1/chat/completions").mock(
            side_effect=_handler
        )
        client = InferenceClient(_pool(), _config(max_concurrent_requests=3))
        try:
            reqs = [
                ChatRequest(messages=[{"role": "user", "content": "x"}])
                for _ in range(10)
            ]
            await client.generate_batch(reqs)
            assert max_active <= 3
        finally:
            await client.close()

    @pytest.mark.asyncio
    @respx.mock
    async def test_load_balances_across_endpoints(self) -> None:
        urls = ["http://n1:8000", "http://n2:8000"]
        for url in urls:
            respx.post(f"{url}/v1/chat/completions").mock(
                return_value=httpx.Response(200, json=_chat_ok("ok"))
            )
        client = InferenceClient(_pool(urls), _config())
        try:
            reqs = [
                ChatRequest(messages=[{"role": "user", "content": "x"}])
                for _ in range(6)
            ]
            resps = await client.generate_batch(reqs)
            used = {r.endpoint_url for r in resps}
            assert len(used) == 2
        finally:
            await client.close()


class TestReasoningAndUsage:
    """Reasoning models (Ergo, gpt-oss) return the reasoning apart from the answer."""

    async def _generate(self, body: dict) -> ChatResponse:
        respx.post("http://node1:8000/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=body)
        )
        client = InferenceClient(_pool(), _config())
        try:
            req = ChatRequest(messages=[{"role": "user", "content": "hi"}])
            return await client.generate(req)
        finally:
            await client.close()

    @pytest.mark.parametrize("key", ["reasoning", "reasoning_content"])
    @pytest.mark.asyncio
    @respx.mock
    async def test_reasoning_kept_apart_from_text(self, key: str) -> None:
        body = {"choices": [{"message": {"content": "391", key: "17*23 is 391."}}]}
        resp = await self._generate(body)
        assert resp.text == "391"
        assert resp.reasoning == "17*23 is 391."

    @pytest.mark.asyncio
    @respx.mock
    async def test_vllm_usage_flattened(self) -> None:
        # vLLM 0.26 chat completions: no completion_tokens_details, explicit nulls.
        body = {
            "choices": [{"message": {"content": "ok", "reasoning": None}}],
            "usage": {
                "prompt_tokens": 12,
                "total_tokens": 52,
                "completion_tokens": 40,
                "prompt_tokens_details": None,
            },
        }
        resp = await self._generate(body)
        assert resp.reasoning == ""
        assert resp.usage == {"prompt_tokens": 12, "completion_tokens": 40}

    @pytest.mark.asyncio
    @respx.mock
    async def test_reasoning_tokens_when_reported(self) -> None:
        body = {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 30,
                "completion_tokens_details": {"reasoning_tokens": 22},
            },
        }
        resp = await self._generate(body)
        assert resp.usage == {
            "prompt_tokens": 5,
            "completion_tokens": 30,
            "reasoning_tokens": 22,
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_tool_call_only_response(self) -> None:
        body = {
            "choices": [
                {"message": {"content": None, "reasoning": "Use the tool.",
                             "tool_calls": [{"function": {"name": "f"}}]}}
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": None},
        }
        resp = await self._generate(body)
        assert resp.text == ""
        assert resp.reasoning == "Use the tool."
        assert resp.usage == {"prompt_tokens": 3}

    @pytest.mark.asyncio
    @respx.mock
    async def test_absent_fields_keep_defaults(self) -> None:
        resp = await self._generate(_chat_ok("plain"))
        assert resp.text == "plain"
        assert resp.reasoning == ""
        assert resp.usage == {}


class TestChatRequest:
    def test_defaults(self) -> None:
        req = ChatRequest(messages=[{"role": "user", "content": "hi"}])
        assert req.temperature == 0.7
        assert req.max_tokens == 2000

    def test_custom_values(self) -> None:
        req = ChatRequest(
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.1,
            max_tokens=500,
            model="my-model",
        )
        assert req.model == "my-model"


class TestChatResponse:
    def test_success_defaults(self) -> None:
        resp = ChatResponse(text="hello")
        assert resp.success is True
        assert resp.error == ""

    def test_failure(self) -> None:
        resp = ChatResponse(success=False, error="timeout")
        assert resp.text == ""

    def test_new_fields_default_empty(self) -> None:
        resp = ChatResponse(text="hello")
        assert resp.reasoning == ""
        assert resp.usage == {}
