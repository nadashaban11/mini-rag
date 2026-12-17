import unittest
from types import SimpleNamespace

import httpx2
import openai

from mini_rag.core.exceptions import LLMNotConfiguredError, LLMProviderError
from mini_rag.llm.providers.openai_provider import OpenAIProvider


def _chunk(content=None, finish_reason=None, usage=None):
    choices = []
    if content is not None or finish_reason is not None:
        choices = [
            SimpleNamespace(
                delta=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ]
    return SimpleNamespace(choices=choices, usage=usage)


class FakeStream:
    def __init__(self, items):
        self._items = list(items)
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._items:
            raise StopAsyncIteration
        item = self._items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self):
        self.closed = True


class FakeCompletions:
    def __init__(self, stream=None, error=None):
        self.stream = stream
        self.error = error
        self.calls: list[dict] = []
        self.last_stream = None

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        self.last_stream = FakeStream(self.stream or [])
        return self.last_stream


def _provider(completions):
    provider = OpenAIProvider("test-key")
    provider.set_generation_model("gpt-test")
    provider.client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    return provider


class OpenAIProviderStreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_yields_text_finish_reason_and_usage(self) -> None:
        completions = FakeCompletions(
            stream=[
                _chunk(content="Hel"),
                _chunk(content="lo", finish_reason="stop"),
                _chunk(
                    usage=SimpleNamespace(
                        prompt_tokens=12,
                        completion_tokens=2,
                    )
                ),
            ]
        )
        provider = _provider(completions)

        chunks = [
            chunk
            async for chunk in provider.generate_text_stream(
                "hi",
                chat_history=[{"role": "system", "content": "sys"}],
                max_output_tokens=50,
                temperature=0.2,
            )
        ]

        self.assertEqual([c.text for c in chunks if c.text], ["Hel", "lo"])
        self.assertEqual(chunks[-1].finish_reason, None)
        self.assertEqual(chunks[1].finish_reason, "stop")
        self.assertEqual(chunks[-1].input_tokens, 12)
        self.assertEqual(chunks[-1].output_tokens, 2)
        call = completions.calls[0]
        self.assertEqual(call["model"], "gpt-test")
        self.assertTrue(call["stream"])
        self.assertEqual(call["stream_options"], {"include_usage": True})
        self.assertEqual(call["max_tokens"], 50)
        self.assertEqual(call["temperature"], 0.2)
        self.assertEqual(
            call["messages"],
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
            ],
        )
        self.assertTrue(completions.last_stream.closed)

    async def test_early_close_closes_underlying_stream(self) -> None:
        completions = FakeCompletions(
            stream=[_chunk(content="Hel"), _chunk(content="lo", finish_reason="stop")]
        )
        provider = _provider(completions)
        stream = provider.generate_text_stream("hi")

        first = await anext(stream)
        self.assertEqual(first.text, "Hel")
        self.assertFalse(completions.last_stream.closed)

        await stream.aclose()
        self.assertTrue(completions.last_stream.closed)

    async def test_stream_without_finish_reason_is_incomplete(self) -> None:
        provider = _provider(
            FakeCompletions(stream=[_chunk(content="partial")])
        )

        with self.assertRaises(LLMProviderError) as ctx:
            async for _ in provider.generate_text_stream("hi"):
                pass

        self.assertEqual(ctx.exception.error_code, "llm_incomplete_stream")
        self.assertTrue(ctx.exception.retryable)

    async def test_stream_maps_auth_error(self) -> None:
        response = httpx2.Response(
            401,
            request=httpx2.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )
        error = openai.AuthenticationError(
            "bad key", response=response, body=None
        )
        provider = _provider(FakeCompletions(error=error))

        with self.assertRaises(LLMProviderError) as ctx:
            async for _ in provider.generate_text_stream("hi"):
                pass

        self.assertEqual(ctx.exception.error_code, "llm_auth_failed")
        self.assertFalse(ctx.exception.retryable)

    async def test_stream_maps_rate_limit_error(self) -> None:
        response = httpx2.Response(
            429,
            request=httpx2.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )
        error = openai.RateLimitError(
            "slow down", response=response, body=None
        )
        provider = _provider(FakeCompletions(error=error))

        with self.assertRaises(LLMProviderError) as ctx:
            async for _ in provider.generate_text_stream("hi"):
                pass

        self.assertEqual(ctx.exception.error_code, "llm_rate_limited")
        self.assertTrue(ctx.exception.retryable)

    async def test_midstream_error_is_mapped(self) -> None:
        response = httpx2.Response(
            500,
            request=httpx2.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )
        error = openai.InternalServerError(
            "boom", response=response, body=None
        )
        provider = _provider(
            FakeCompletions(stream=[_chunk(content="part"), error])
        )

        seen = []
        with self.assertRaises(LLMProviderError) as ctx:
            async for chunk in provider.generate_text_stream("hi"):
                seen.append(chunk.text)

        self.assertEqual(seen, ["part"])
        self.assertEqual(ctx.exception.error_code, "llm_upstream_error")
        self.assertTrue(ctx.exception.retryable)

    async def test_stream_requires_generation_model(self) -> None:
        provider = OpenAIProvider("test-key")

        with self.assertRaises(LLMNotConfiguredError):
            async for _ in provider.generate_text_stream("hi"):
                pass


if __name__ == "__main__":
    unittest.main()
