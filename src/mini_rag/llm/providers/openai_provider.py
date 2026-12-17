import inspect
import logging
from collections.abc import AsyncIterator

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)

from ...core.error_codes import ChatErrorCode
from ...core.exceptions import LLMNotConfiguredError, LLMProviderError, MiniRagError
from ..enums import DocumentTypeEnum, OpenAIEnums
from ..interface import GenerationStreamChunk, LLMInterface

logger = logging.getLogger(__name__)


def _map_provider_error(exc: Exception) -> LLMProviderError:
    if isinstance(exc, AuthenticationError):
        return LLMProviderError(
            "OpenAI authentication failed",
            error_code=ChatErrorCode.LLM_AUTH_FAILED.value,
            retryable=False,
        )
    if isinstance(exc, RateLimitError):
        return LLMProviderError(
            "OpenAI rate limit exceeded",
            error_code=ChatErrorCode.LLM_RATE_LIMITED.value,
            retryable=True,
        )
    if isinstance(exc, APITimeoutError):
        return LLMProviderError(
            "OpenAI request timed out",
            error_code=ChatErrorCode.LLM_TIMEOUT.value,
            retryable=True,
        )
    if isinstance(exc, APIConnectionError):
        return LLMProviderError(
            "OpenAI connection failed",
            error_code=ChatErrorCode.LLM_UPSTREAM_ERROR.value,
            retryable=True,
        )
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        if status in (401, 403):
            return LLMProviderError(
                f"OpenAI request rejected with status {status}",
                error_code=ChatErrorCode.LLM_AUTH_FAILED.value,
                retryable=False,
            )
        if status == 429:
            return LLMProviderError(
                "OpenAI rate limit exceeded",
                error_code=ChatErrorCode.LLM_RATE_LIMITED.value,
                retryable=True,
            )
        return LLMProviderError(
            f"OpenAI request failed with status {status}",
            error_code=ChatErrorCode.LLM_UPSTREAM_ERROR.value,
            retryable=bool(status and status >= 500),
        )
    return LLMProviderError(
        "OpenAI request failed",
        error_code=ChatErrorCode.LLM_UPSTREAM_ERROR.value,
        retryable=True,
    )


class OpenAIProvider(LLMInterface):

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        default_generation_max_output_tokens: int = 1000,
        default_generation_temperature: float = 0.1,
    ):
        self.default_generation_max_output_tokens = default_generation_max_output_tokens
        self.default_generation_temperature = default_generation_temperature

        self.generation_model_id = None

        self.embedding_model_id = None
        self.embedding_size = None

        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    def set_generation_model(self, model_id: str):
        self.generation_model_id = model_id

    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    def _build_messages(
        self,
        prompt: str,
        chat_history: list[dict] | None,
    ) -> list[dict]:
        return [
            *(chat_history or []),
            self.construct_prompt(prompt=prompt, role=OpenAIEnums.USER.value),
        ]

    def _resolve_generation_params(
        self,
        max_output_tokens: int | None,
        temperature: float | None,
    ) -> tuple[int, float]:
        resolved_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else self.default_generation_max_output_tokens
        )
        resolved_temperature = (
            temperature
            if temperature is not None
            else self.default_generation_temperature
        )
        return resolved_tokens, resolved_temperature

    async def generate_text(
        self,
        prompt: str,
        chat_history: list[dict] | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        if not self.generation_model_id:
            raise LLMNotConfiguredError("Generation model for OpenAI was not set")

        max_output_tokens, temperature = self._resolve_generation_params(
            max_output_tokens, temperature
        )
        messages = self._build_messages(prompt, chat_history)

        try:
            response = await self.client.chat.completions.create(
                model=self.generation_model_id,
                messages=messages,
                max_tokens=max_output_tokens,
                temperature=temperature,
            )
        except MiniRagError:
            raise
        except Exception as exc:
            logger.exception("OpenAI generation failed")
            raise _map_provider_error(exc) from exc

        content = response.choices[0].message.content if response.choices else None
        if not content:
            raise LLMProviderError(
                "OpenAI returned an empty response",
                error_code=ChatErrorCode.LLM_EMPTY_RESPONSE.value,
                retryable=False,
            )
        return content

    def generate_text_stream(
        self,
        prompt: str,
        chat_history: list[dict] | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[GenerationStreamChunk]:
        if not self.generation_model_id:
            raise LLMNotConfiguredError("Generation model for OpenAI was not set")

        max_output_tokens, temperature = self._resolve_generation_params(
            max_output_tokens, temperature
        )
        messages = self._build_messages(prompt, chat_history)
        return self._stream_generation(
            messages=messages,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )

    async def _stream_generation(
        self,
        messages: list[dict],
        max_output_tokens: int,
        temperature: float,
    ) -> AsyncIterator[GenerationStreamChunk]:
        stream = None
        try:
            stream = await self.client.chat.completions.create(
                model=self.generation_model_id,
                messages=messages,
                max_tokens=max_output_tokens,
                temperature=temperature,
                stream=True,
                stream_options={"include_usage": True},
            )
            input_tokens = None
            output_tokens = None
            saw_finish_reason = False
            async for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    input_tokens = (
                        getattr(usage, "prompt_tokens", None)
                        or getattr(usage, "input_tokens", None)
                        or input_tokens
                    )
                    output_tokens = (
                        getattr(usage, "completion_tokens", None)
                        or getattr(usage, "output_tokens", None)
                        or output_tokens
                    )

                choices = getattr(chunk, "choices", None) or []
                text = ""
                finish_reason = None
                if choices:
                    choice = choices[0]
                    delta = getattr(choice, "delta", None)
                    if delta is not None:
                        text = getattr(delta, "content", None) or ""
                    finish_reason = getattr(choice, "finish_reason", None)
                    if finish_reason is not None:
                        saw_finish_reason = True

                if text or finish_reason is not None or (usage is not None and not choices):
                    yield GenerationStreamChunk(
                        text=text,
                        finish_reason=finish_reason,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    )

            if not saw_finish_reason:
                raise LLMProviderError(
                    "OpenAI stream ended without a finish reason",
                    error_code=ChatErrorCode.LLM_INCOMPLETE_STREAM.value,
                    retryable=True,
                )
        except MiniRagError:
            raise
        except Exception as exc:
            logger.exception("OpenAI streaming generation failed")
            raise _map_provider_error(exc) from exc
        finally:
            if stream is not None:
                close = getattr(stream, "close", None) or getattr(
                    stream, "aclose", None
                )
                if close is not None:
                    try:
                        result = close()
                        if inspect.isawaitable(result):
                            await result
                    except Exception:
                        logger.warning(
                            "Failed to close OpenAI streaming response",
                            exc_info=True,
                        )

    async def embed_text(
        self,
        text: str,
        document_type: DocumentTypeEnum | None = None,
    ) -> list[float]:
        if not self.embedding_model_id:
            raise LLMNotConfiguredError("Embedding model for OpenAI was not set")

        try:
            response = await self.client.embeddings.create(
                model=self.embedding_model_id,
                input=text,
            )
        except MiniRagError:
            raise
        except Exception as exc:
            logger.exception("OpenAI embedding failed")
            raise _map_provider_error(exc) from exc

        if not response.data:
            raise LLMProviderError(
                "OpenAI returned no embedding",
                error_code=ChatErrorCode.LLM_INVALID_RESPONSE.value,
                retryable=False,
            )
        return response.data[0].embedding

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not self.embedding_model_id:
            raise LLMNotConfiguredError("Embedding model for OpenAI was not set")
        if not texts:
            return []
        try:
            response = await self.client.embeddings.create(
                model=self.embedding_model_id,
                input=texts,
            )
        except MiniRagError:
            raise
        except Exception as exc:
            logger.exception("OpenAI embedding failed")
            raise _map_provider_error(exc) from exc
        if not response.data or len(response.data) != len(texts):
            raise LLMProviderError(
                f"OpenAI returned {len(response.data)} embeddings "
                f"for {len(texts)} inputs",
                error_code=ChatErrorCode.LLM_INVALID_RESPONSE.value,
                retryable=False,
            )

        items = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in items] != list(range(len(texts))):
            raise LLMProviderError(
                "OpenAI returned unexpected embedding indexes",
                error_code=ChatErrorCode.LLM_INVALID_RESPONSE.value,
                retryable=False,
            )
        return [item.embedding for item in items]

    def construct_prompt(self, prompt: str, role: str) -> dict:
        return {"role": role, "content": prompt.strip()}

    async def aclose(self) -> None:
        await self.client.close()
