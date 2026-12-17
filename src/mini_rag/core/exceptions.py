class MiniRagError(Exception):
    """Base class for all mini-rag domain errors.

    The single handler in main.py catches this class only,
    so random ValueError/RuntimeError bugs still surface as 500.
    """

    status_code: int = 500
    message: str = "Internal server error"

    def __init__(self, message: str | None = None):
        super().__init__(message or self.message)
        if message is not None:
            self.message = message


class InvalidProjectIdError(MiniRagError):
    """Raised when project_id fails validation."""

    status_code: int = 400
    message: str = "Invalid project ID"


class InvalidFileTypeError(MiniRagError):
    """Raised when uploaded file content type is not allowed."""

    status_code: int = 415
    message: str = "File type is not supported"


class FileTooLargeError(MiniRagError):
    """Raised when uploaded file exceeds the max size."""

    status_code: int = 413
    message: str = "File size exceeded"

class ProjectFileNotFoundError(MiniRagError):
    """Raised when the requested file does not exist in the project folder."""

    status_code: int = 404
    message: str = "File not found"


class UnsupportedProcessingTypeError(MiniRagError):
    """Raised when the file extension has no loader for processing."""

    status_code: int = 415
    message: str = "File type cannot be processed"


class EmptyProcessingResultError(MiniRagError):
    """Raised when processing finishes but produces no chunks."""

    status_code: int = 422
    message: str = "No content could be extracted from the file"

class ProjectNotFoundError(MiniRagError):
    """Raised when the requested project does not exist."""

    status_code: int = 404
    message: str = "Project not found"

class LLMNotConfiguredError(MiniRagError):
    """Raised when an LLM provider is selected but its settings are missing."""

    status_code: int = 500
    message: str = "LLM provider is not configured"
    error_code: str = "llm_not_configured"
    retryable: bool = False


class UnsupportedLLMProviderError(MiniRagError):
    """Raised when the selected LLM provider has no implementation."""

    status_code: int = 500
    message: str = "LLM provider is not supported"
    error_code: str = "chat_internal_error"
    retryable: bool = False


class LLMProviderError(MiniRagError):
    """Raised when a call to the LLM provider fails."""

    status_code: int = 502
    message: str = "The LLM provider request failed"
    error_code: str = "llm_upstream_error"
    retryable: bool = True

    def __init__(
        self,
        message: str | None = None,
        *,
        error_code: str | None = None,
        retryable: bool | None = None,
    ):
        super().__init__(message)
        if error_code is not None:
            self.error_code = error_code
        if retryable is not None:
            self.retryable = retryable


class ChatError(MiniRagError):
    """Domain error carrying a stable chat error code."""

    status_code: int = 500
    message: str = "Chat failed"
    error_code: str = "chat_internal_error"
    retryable: bool = False

    def __init__(
        self,
        message: str | None = None,
        *,
        error_code: str | None = None,
        retryable: bool | None = None,
        status_code: int | None = None,
    ):
        super().__init__(message)
        if error_code is not None:
            self.error_code = error_code
        if retryable is not None:
            self.retryable = retryable
        if status_code is not None:
            self.status_code = status_code


class ConversationNotFoundError(MiniRagError):
    """Raised when the requested conversation does not exist in the project."""

    status_code: int = 404
    message: str = "Conversation not found"


class InvalidFileNameError(MiniRagError):
    """Raised when the file name is invalid or empty."""

    status_code: int = 400
    message: str = "Invalid file name"
