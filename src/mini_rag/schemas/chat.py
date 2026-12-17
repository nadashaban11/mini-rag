import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import PydanticCustomError

from ..core.config import get_settings


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    conversation_id: uuid.UUID | None = None

    @field_validator("query", mode="before")
    @classmethod
    def strip_query(cls, value):
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("query")
    @classmethod
    def validate_query_length(cls, value: str) -> str:
        max_chars = get_settings().CHAT_MAX_QUERY_CHARS
        if len(value) > max_chars:
            raise PydanticCustomError(
                "string_too_long",
                "String should have at most {max_length} characters",
                {"max_length": max_chars},
            )
        return value
