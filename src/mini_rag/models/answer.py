import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    false,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from ..core.error_codes import ChatErrorCode
from .base import Base


class AttemptStatus(StrEnum):
    RUNNING = "running"
    ANSWERED = "answered"
    REFUSED = "refused"
    INCOMPLETE = "incomplete"
    FAILED = "failed"


class CitationStatus(StrEnum):
    PENDING = "pending"
    VERIFIED = "verified"
    FAILED = "failed"


ATTEMPT_STATUS_VALUES = ", ".join(
    f"'{status.value}'" for status in AttemptStatus
)
CITATION_STATUS_VALUES = ", ".join(
    f"'{status.value}'" for status in CitationStatus
)


class AnswerAttempt(Base):
    __tablename__ = "answer_attempts"
    __table_args__ = (
        CheckConstraint(
            f"status IN ({ATTEMPT_STATUS_VALUES})",
            name="ck_answer_attempts_status",
        ),
        CheckConstraint(
            f"citation_status IN ({CITATION_STATUS_VALUES})",
            name="ck_answer_attempts_citation_status",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    conversation_uuid: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    user_message_uuid: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), index=True
    )
    assistant_message_uuid: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("messages.id", ondelete="SET NULL"), nullable=True
    )
    status: Mapped[str] = mapped_column(
        String(20),
        default=AttemptStatus.RUNNING.value,
        server_default=AttemptStatus.RUNNING.value,
    )
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    citation_status: Mapped[str] = mapped_column(
        String(20),
        default=CitationStatus.PENDING.value,
        server_default=CitationStatus.PENDING.value,
    )
    provider: Mapped[str | None] = mapped_column(String(50), nullable=True)
    model_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    prompt_version: Mapped[str | None] = mapped_column(String(50), nullable=True)
    retrieval_version: Mapped[str | None] = mapped_column(
        String(50), nullable=True
    )
    prompt_tokens: Mapped[int | None] = mapped_column(nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class AnswerAttemptEvidence(Base):
    __tablename__ = "answer_attempt_evidence"
    __table_args__ = (
        UniqueConstraint(
            "attempt_uuid",
            "target_type",
            "chunk_uuid",
            name="uq_answer_attempt_evidence_target",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    attempt_uuid: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("answer_attempts.id", ondelete="CASCADE"), index=True
    )
    target_type: Mapped[str] = mapped_column(
        String(20), default="chunk", server_default="chunk"
    )
    chunk_uuid: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("chunks.id", ondelete="SET NULL"), nullable=True, index=True
    )
    vector_rank: Mapped[int | None] = mapped_column(Integer(), nullable=True)
    keyword_rank: Mapped[int | None] = mapped_column(Integer(), nullable=True)
    rrf_score: Mapped[float | None] = mapped_column(Float(), nullable=True)
    final_rank: Mapped[int] = mapped_column(Integer())
    selected_for_prompt: Mapped[bool] = mapped_column(
        Boolean(), default=False, server_default=false()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class AnswerCitation(Base):
    __tablename__ = "answer_citations"
    __table_args__ = (
        UniqueConstraint(
            "attempt_uuid",
            "marker",
            name="uq_answer_citations_attempt_marker",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    attempt_uuid: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("answer_attempts.id", ondelete="CASCADE"), index=True
    )
    chunk_uuid: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("chunks.id", ondelete="SET NULL"), nullable=True, index=True
    )
    marker: Mapped[str] = mapped_column(String(16))
    citation_order: Mapped[int] = mapped_column(Integer())
    chunk_text: Mapped[str] = mapped_column(Text())
    locator: Mapped[str | None] = mapped_column(String(200), nullable=True)
    title: Mapped[str | None] = mapped_column(String(500), nullable=True)
    url: Mapped[str | None] = mapped_column(String(2000), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
