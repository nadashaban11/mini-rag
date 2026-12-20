import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class HistoryCitationResponse(BaseModel):
    marker: str
    citation_order: int
    chunk_id: uuid.UUID | None = None
    title: str | None = None
    url: str | None = None
    locator: str | None = None
    chunk_text: str


class HistoryMessageResponse(BaseModel):
    id: uuid.UUID
    position: int
    role: str
    content: str
    created_at: datetime
    sources: list[dict] | None = None


class HistoryTurnResponse(BaseModel):
    attempt_id: uuid.UUID
    status: str
    error_code: str | None = None
    citation_status: str
    provider: str | None = None
    model_id: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    created_at: datetime
    finished_at: datetime | None = None
    user_message: HistoryMessageResponse | None = None
    assistant_message: HistoryMessageResponse | None = None
    citations: list[HistoryCitationResponse] = Field(default_factory=list)


class ConversationSummaryResponse(BaseModel):
    conversation_id: uuid.UUID
    created_at: datetime
    summary: str | None = None
    summary_through_position: int | None = None
    message_count: int


class ConversationListResponse(BaseModel):
    project_id: str
    limit: int
    offset: int
    conversations: list[ConversationSummaryResponse]


class ConversationHistoryResponse(BaseModel):
    conversation_id: uuid.UUID
    project_id: str
    created_at: datetime
    summary: str | None = None
    summary_through_position: int | None = None
    turns: list[HistoryTurnResponse]
