from functools import lru_cache

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..llm.enums import LLMEnums


class Settings(BaseSettings):

    FILE_ALLOWED_TYPES: list[str]
    FILE_MAX_SIZE: int
    FILE_DEFAULT_CHUNK_SIZE: int

    POSTGRES_USER: str
    POSTGRES_PASSWORD: str
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5433
    POSTGRES_DB: str

    GENERATION_BACKEND: LLMEnums = LLMEnums.OPENAI
    EMBEDDING_BACKEND: LLMEnums = LLMEnums.OPENAI

    OPENAI_API_KEY: SecretStr | None = None
    OPENAI_BASE_URL: str | None = None

    GENERATION_MODEL_ID: str
    EMBEDDING_MODEL_ID: str
    EMBEDDING_SIZE: int
    EMBEDDING_BATCH_SIZE: int = Field(default=50, gt=0)
    GENERATION_DEFAULT_MAX_TOKENS: int = 1000
    GENERATION_DEFAULT_TEMPERATURE: float = 0.1

    CHAT_COMPACTION_TRIGGER_MESSAGES: int = Field(default=100, gt=0)
    CHAT_COMPACTION_TRIGGER_TOKENS: int = Field(default=6000, gt=0)
    CHAT_COMPACTION_KEEP_MESSAGES: int = Field(default=12, gt=0)
    CHAT_COMPACTION_CHUNK_TOKENS: int = Field(default=2000, gt=0)
    CHAT_COMPACTION_MAX_CHUNKS: int = Field(default=8, gt=0)
    CHAT_SUMMARY_MAX_TOKENS: int = Field(default=1000, gt=0)
    CHAT_CHARS_PER_TOKEN: int = Field(default=4, gt=0)
    CHAT_RETRIEVAL_LIMIT: int = Field(default=50, gt=0)
    CHAT_RETRIEVAL_MIN_SIMILARITY: float = Field(
        default=0.25, ge=-1.0, le=1.0
    )
    CHAT_RRF_K: int = Field(default=60, gt=0)
    CHAT_EVIDENCE_MAX_ITEMS: int = Field(default=8, gt=0)
    CHAT_EVIDENCE_MAX_CHARS: int = Field(default=6000, gt=0)
    CHAT_EVIDENCE_SNIPPET_CHARS: int = Field(default=500, gt=0)
    CHAT_MAX_QUERY_CHARS: int = Field(default=10000, gt=0)

    model_config = SettingsConfigDict(env_file=".env")

    @model_validator(mode="after")
    def validate_chat_compaction_budget(self):
        if (
            self.CHAT_COMPACTION_KEEP_MESSAGES
            >= self.CHAT_COMPACTION_TRIGGER_MESSAGES
        ):
            raise ValueError(
                "CHAT_COMPACTION_KEEP_MESSAGES must be smaller than "
                "CHAT_COMPACTION_TRIGGER_MESSAGES"
            )
        return self

    @property
    def DATABASE_URL(self) -> str:
        return (
            f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()