from enum import StrEnum


class ChatErrorCode(StrEnum):
    LLM_NOT_CONFIGURED = "llm_not_configured"
    LLM_AUTH_FAILED = "llm_auth_failed"
    LLM_RATE_LIMITED = "llm_rate_limited"
    LLM_TIMEOUT = "llm_timeout"
    LLM_UPSTREAM_ERROR = "llm_upstream_error"
    LLM_INVALID_RESPONSE = "llm_invalid_response"
    LLM_EMPTY_RESPONSE = "llm_empty_response"
    LLM_INCOMPLETE_STREAM = "llm_incomplete_stream"
    LLM_CONTENT_FILTERED = "llm_content_filtered"
    CLIENT_DISCONNECTED = "client_disconnected"
    CHAT_INTERNAL_ERROR = "chat_internal_error"
    CHAT_PERSIST_FAILED = "chat_persist_failed"


RETRYABLE_ERROR_CODES = frozenset(
    {
        ChatErrorCode.LLM_RATE_LIMITED.value,
        ChatErrorCode.LLM_TIMEOUT.value,
        ChatErrorCode.LLM_UPSTREAM_ERROR.value,
        ChatErrorCode.LLM_INCOMPLETE_STREAM.value,
    }
)
