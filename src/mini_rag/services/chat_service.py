import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.config import Settings
from ..core.error_codes import ChatErrorCode
from ..core.exceptions import (
    ChatError,
    ConversationNotFoundError,
    InvalidProjectIdError,
    LLMNotConfiguredError,
    LLMProviderError,
    MiniRagError,
    ProjectNotFoundError,
)
from ..llm.interface import GenerationStreamChunk, LLMInterface
from ..models import (
    AnswerAttempt,
    AnswerCitation,
    AttemptStatus,
    CitationStatus,
    Conversation,
    Message,
    MessageRole,
)
from ..repositories import (
    AnswerAttemptRepository,
    AnswerCitationRepository,
    AnswerEvidenceRepository,
    ChunkRepository,
    ConversationRepository,
    MessagePositionConflict,
    MessageRepository,
    ProjectRepository,
)
from .chat_prompt import PROMPT_VERSION, REFUSAL_TEXT, build_system_prompt
from .citations import build_citations
from .compaction import CompactionService
from .embedding_service import EmbeddingService
from .evidence import (
    SelectedEvidence,
    build_candidates,
    build_evidence_rows,
    evidence_payload,
    select_evidence,
)
from .file_service import FileService
from .retrieval_service import RETRIEVAL_VERSION, RetrievalService

logger = logging.getLogger(__name__)

PERSIST_TIMEOUT_SECONDS = 10.0
MESSAGE_POSITION_RETRIES = 3


@dataclass(frozen=True)
class ChatStart:
    conversation_uuid: uuid.UUID
    user_message_uuid: uuid.UUID
    answer_attempt_uuid: uuid.UUID
    assistant_message_uuid: uuid.UUID
    query: str
    selected_evidence: list[SelectedEvidence]
    refusal: bool
    provider_stream: AsyncIterator[GenerationStreamChunk] | None = None


@dataclass(frozen=True)
class ChatOutcome:
    answer_text: str
    status: AttemptStatus
    error_code: str | None = None
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class PersistResult:
    assistant_message_id: uuid.UUID | None
    status: AttemptStatus
    citation_status: CitationStatus | None
    error_code: str | None = None
    persisted: bool = True


@dataclass
class _StreamState:
    answer_text: str = ""
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


def _log_background_persist_task(task: asyncio.Task) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error("Background chat persistence failed", exc_info=exc)
        return
    result = task.result()
    if isinstance(result, PersistResult) and not result.persisted:
        logger.warning(
            "Background chat persistence completed unsuccessfully: %s",
            result.error_code,
        )


class ChatService:
    def __init__(
        self,
        session_factory: Callable[[], AsyncSession],
        generation_llm: LLMInterface,
        embedding_service: EmbeddingService,
        compaction_service: CompactionService,
        file_service: FileService,
        settings: Settings,
    ):
        self.session_factory = session_factory
        self.generation_llm = generation_llm
        self.embedding_service = embedding_service
        self.compaction_service = compaction_service
        self.file_service = file_service
        self.settings = settings

    @staticmethod
    def _role_value(role) -> str:
        return role.value if hasattr(role, "value") else str(role)

    def _provider_name(self) -> str:
        backend = self.settings.GENERATION_BACKEND
        return backend.value if hasattr(backend, "value") else str(backend)

    async def _embed_query(self, query: str) -> list[float]:
        embeddings = await self.embedding_service.embed_texts([query])
        if len(embeddings) != 1:
            raise LLMProviderError(
                f"Embedding provider returned {len(embeddings)} vectors for one query",
                error_code=ChatErrorCode.LLM_INVALID_RESPONSE.value,
                retryable=False,
            )
        return embeddings[0]

    async def _mark_attempt_failed(
        self, attempt_uuid: uuid.UUID, error_code: str
    ) -> None:
        try:
            async with self.session_factory() as session:
                attempt = await AnswerAttemptRepository(session).get_by_id(
                    attempt_uuid
                )
                if attempt is None:
                    return
                attempt.status = AttemptStatus.FAILED.value
                attempt.error_code = error_code
                attempt.finished_at = datetime.now(timezone.utc)
                await session.commit()
        except Exception:
            logger.warning(
                "Failed to mark answer attempt %s as failed",
                attempt_uuid,
                exc_info=True,
            )

    async def prepare_chat(
        self,
        project_id: str,
        query: str,
        conversation_id: uuid.UUID | None = None,
    ) -> ChatStart:
        if not self.file_service.validate_project_id(project_id):
            raise InvalidProjectIdError()

        conversation_uuid = uuid.uuid4()
        attempt_uuid = uuid.uuid4()
        user_message_uuid = uuid.uuid4()
        assistant_message_uuid = uuid.uuid4()
        resolved_project_uuid: uuid.UUID | None = None

        try:
            async with self.session_factory() as session:
                project = await ProjectRepository(session).get_by_project_id(
                    project_id
                )
                if project is None:
                    raise ProjectNotFoundError()
                resolved_project_uuid = project.id

                conversation_repo = ConversationRepository(session)
                if conversation_id is not None:
                    conversation = await conversation_repo.get_by_id_and_project(
                        conversation_id, project.id
                    )
                    if conversation is None:
                        raise ConversationNotFoundError()
                    conversation_uuid = conversation.id
                else:
                    conversation = Conversation(
                        id=conversation_uuid,
                        project_uuid=project.id,
                    )
                    await conversation_repo.add(conversation)
                    conversation_uuid = conversation.id

                message_repo = MessageRepository(session)
                position = await message_repo.get_next_position(
                    conversation_uuid
                )
                user_message = Message(
                    id=user_message_uuid,
                    conversation_uuid=conversation_uuid,
                    position=position,
                    role=MessageRole.USER.value,
                    content=query,
                )
                await message_repo.add_many([user_message])

                attempt = AnswerAttempt(
                    id=attempt_uuid,
                    conversation_uuid=conversation_uuid,
                    user_message_uuid=user_message_uuid,
                    status=AttemptStatus.RUNNING.value,
                    citation_status=CitationStatus.PENDING.value,
                    provider=self._provider_name(),
                    model_id=self.settings.GENERATION_MODEL_ID,
                    prompt_version=PROMPT_VERSION,
                    retrieval_version=RETRIEVAL_VERSION,
                )
                await AnswerAttemptRepository(session).add(attempt)
                await session.commit()
        except asyncio.CancelledError:
            raise
        except MiniRagError:
            raise
        except Exception as exc:
            logger.exception("Failed to start chat for project %s", project_id)
            raise ChatError(
                "Failed to start chat",
                error_code=ChatErrorCode.CHAT_INTERNAL_ERROR.value,
                retryable=False,
                status_code=500,
            ) from exc

        try:
            try:
                await self.compaction_service.compact_if_needed(
                    conversation_uuid
                )
            except Exception:
                logger.warning(
                    "Best-effort compaction failed for conversation %s",
                    conversation_uuid,
                    exc_info=True,
                )

            query_embedding = await self._embed_query(query)

            async with self.session_factory() as session:
                conversation = await ConversationRepository(session).get_by_id(
                    conversation_uuid
                )
                if conversation is None:
                    raise ConversationNotFoundError()
                summary = conversation.summary
                watermark = conversation.summary_through_position

                history = await MessageRepository(
                    session
                ).get_history_by_conversation(conversation_uuid)
                if watermark is not None:
                    history = [
                        message
                        for message in history
                        if message.position > watermark
                    ]
                if self.compaction_service.should_compact(history):
                    history = self.compaction_service.recent_window(history)
                plain_history = [
                    {
                        "role": self._role_value(message.role),
                        "content": message.content,
                    }
                    for message in history
                ]

                matches = await RetrievalService(
                    ChunkRepository(session),
                    self.embedding_service,
                    min_similarity=self.settings.CHAT_RETRIEVAL_MIN_SIMILARITY,
                    rrf_k=self.settings.CHAT_RRF_K,
                ).search_hybrid_by_embedding(
                    resolved_project_uuid,
                    query,
                    query_embedding,
                    self.settings.CHAT_RETRIEVAL_LIMIT,
                )
                candidates = build_candidates(matches)
                selected = select_evidence(
                    candidates,
                    max_items=self.settings.CHAT_EVIDENCE_MAX_ITEMS,
                    max_chars=self.settings.CHAT_EVIDENCE_MAX_CHARS,
                    snippet_chars=self.settings.CHAT_EVIDENCE_SNIPPET_CHARS,
                )
                evidence_rows = build_evidence_rows(
                    attempt_uuid, candidates, selected
                )
                if evidence_rows:
                    try:
                        await AnswerEvidenceRepository(session).add_many(
                            evidence_rows
                        )
                        await session.commit()
                    except SQLAlchemyError as exc:
                        await session.rollback()
                        raise ChatError(
                            "Failed to persist chat evidence",
                            error_code=ChatErrorCode.CHAT_PERSIST_FAILED.value,
                            retryable=False,
                            status_code=500,
                        ) from exc
                else:
                    await session.commit()

            if not selected:
                return ChatStart(
                    conversation_uuid=conversation_uuid,
                    user_message_uuid=user_message_uuid,
                    answer_attempt_uuid=attempt_uuid,
                    assistant_message_uuid=assistant_message_uuid,
                    query=query,
                    selected_evidence=[],
                    refusal=True,
                    provider_stream=None,
                )

            system_prompt = build_system_prompt(selected, summary)
            chat_history = [
                {"role": "system", "content": system_prompt},
                *plain_history,
            ]
            provider_stream = self.generation_llm.generate_text_stream(
                prompt=query,
                chat_history=chat_history,
                max_output_tokens=self.settings.GENERATION_DEFAULT_MAX_TOKENS,
                temperature=self.settings.GENERATION_DEFAULT_TEMPERATURE,
            )
            return ChatStart(
                conversation_uuid=conversation_uuid,
                user_message_uuid=user_message_uuid,
                answer_attempt_uuid=attempt_uuid,
                assistant_message_uuid=assistant_message_uuid,
                query=query,
                selected_evidence=selected,
                refusal=False,
                provider_stream=provider_stream,
            )
        except asyncio.CancelledError:
            await self._mark_attempt_failed(
                attempt_uuid, ChatErrorCode.CLIENT_DISCONNECTED.value
            )
            raise
        except ChatError as exc:
            await self._mark_attempt_failed(attempt_uuid, exc.error_code)
            raise
        except LLMProviderError as exc:
            await self._mark_attempt_failed(attempt_uuid, exc.error_code)
            status_code = 503 if exc.retryable else 500
            raise ChatError(
                exc.message,
                error_code=exc.error_code,
                retryable=exc.retryable,
                status_code=status_code,
            ) from exc
        except LLMNotConfiguredError as exc:
            await self._mark_attempt_failed(attempt_uuid, exc.error_code)
            raise ChatError(
                exc.message,
                error_code=exc.error_code,
                retryable=False,
                status_code=500,
            ) from exc
        except MiniRagError:
            await self._mark_attempt_failed(
                attempt_uuid, ChatErrorCode.CHAT_INTERNAL_ERROR.value
            )
            raise
        except SQLAlchemyError as exc:
            logger.exception(
                "Chat preparation failed for attempt %s",
                attempt_uuid,
            )
            await self._mark_attempt_failed(
                attempt_uuid, ChatErrorCode.CHAT_INTERNAL_ERROR.value
            )
            raise ChatError(
                "Chat preparation failed",
                error_code=ChatErrorCode.CHAT_INTERNAL_ERROR.value,
                retryable=False,
                status_code=500,
            ) from exc
        except Exception as exc:
            logger.exception(
                "Chat preparation failed for attempt %s",
                attempt_uuid,
            )
            await self._mark_attempt_failed(
                attempt_uuid, ChatErrorCode.CHAT_INTERNAL_ERROR.value
            )
            raise ChatError(
                "Chat preparation failed",
                error_code=ChatErrorCode.CHAT_INTERNAL_ERROR.value,
                retryable=False,
                status_code=500,
            ) from exc

    @staticmethod
    def _apply_attempt_outcome(
        attempt: AnswerAttempt,
        outcome: ChatOutcome,
        citation_status: CitationStatus,
    ) -> None:
        attempt.status = outcome.status.value
        attempt.error_code = outcome.error_code
        attempt.citation_status = citation_status.value
        attempt.prompt_tokens = outcome.input_tokens
        attempt.completion_tokens = outcome.output_tokens
        attempt.finished_at = datetime.now(timezone.utc)

    async def _persist_assistant_once(
        self,
        plan: ChatStart,
        outcome: ChatOutcome,
    ) -> PersistResult:
        if outcome.status == AttemptStatus.ANSWERED:
            citation_status, citation_rows = build_citations(
                plan.answer_attempt_uuid,
                outcome.answer_text,
                plan.selected_evidence,
            )
        else:
            citation_status = CitationStatus.PENDING
            citation_rows = []

        async with self.session_factory() as session:
            try:
                message_repo = MessageRepository(session)
                position = await message_repo.get_next_position(
                    plan.conversation_uuid
                )
                assistant_message = Message(
                    id=plan.assistant_message_uuid,
                    conversation_uuid=plan.conversation_uuid,
                    position=position,
                    role=MessageRole.ASSISTANT.value,
                    content=outcome.answer_text,
                    sources=(
                        evidence_payload(plan.selected_evidence)
                        if plan.selected_evidence
                        else None
                    ),
                )
                await message_repo.add_many([assistant_message])

                attempt = await AnswerAttemptRepository(session).get_by_id(
                    plan.answer_attempt_uuid
                )
                if attempt is None:
                    raise RuntimeError(
                        "Answer attempt disappeared before persistence"
                    )
                attempt.assistant_message_uuid = assistant_message.id
                self._apply_attempt_outcome(
                    attempt, outcome, citation_status
                )
                if citation_rows:
                    await AnswerCitationRepository(session).add_many(
                        citation_rows
                    )
                await session.commit()
                return PersistResult(
                    assistant_message_id=assistant_message.id,
                    status=outcome.status,
                    citation_status=(
                        citation_status
                        if outcome.status == AttemptStatus.ANSWERED
                        else None
                    ),
                    error_code=outcome.error_code,
                    persisted=True,
                )
            except MessagePositionConflict:
                await session.rollback()
                raise
            except Exception:
                await session.rollback()
                raise

    async def _persist_assistant_with_retries(
        self,
        plan: ChatStart,
        outcome: ChatOutcome,
    ) -> PersistResult:
        for retry_index in range(MESSAGE_POSITION_RETRIES + 1):
            try:
                return await self._persist_assistant_once(plan, outcome)
            except MessagePositionConflict:
                if retry_index == MESSAGE_POSITION_RETRIES:
                    raise
        raise RuntimeError("Unreachable persistence retry state")

    async def _persist_attempt_only(
        self,
        plan: ChatStart,
        outcome: ChatOutcome,
        citation_status: CitationStatus,
    ) -> PersistResult:
        async with self.session_factory() as session:
            try:
                attempt = await AnswerAttemptRepository(session).get_by_id(
                    plan.answer_attempt_uuid
                )
                if attempt is None:
                    raise RuntimeError(
                        "Answer attempt disappeared before persistence"
                    )
                attempt.assistant_message_uuid = None
                self._apply_attempt_outcome(
                    attempt, outcome, citation_status
                )
                await session.commit()
                return PersistResult(
                    assistant_message_id=None,
                    status=outcome.status,
                    citation_status=None,
                    error_code=outcome.error_code,
                    persisted=True,
                )
            except Exception:
                await session.rollback()
                raise

    async def _persist_outcome(
        self,
        plan: ChatStart,
        outcome: ChatOutcome,
    ) -> PersistResult:
        try:
            if outcome.answer_text.strip():
                return await self._persist_assistant_with_retries(
                    plan, outcome
                )
            return await self._persist_attempt_only(
                plan, outcome, CitationStatus.PENDING
            )
        except Exception:
            logger.exception(
                "Failed to persist chat outcome for attempt %s",
                plan.answer_attempt_uuid,
            )
            await self._mark_attempt_failed(
                plan.answer_attempt_uuid,
                ChatErrorCode.CHAT_PERSIST_FAILED.value,
            )
            return PersistResult(
                assistant_message_id=None,
                status=AttemptStatus.FAILED,
                citation_status=None,
                error_code=ChatErrorCode.CHAT_PERSIST_FAILED.value,
                persisted=False,
            )

    async def _await_task_bounded(
        self, task: asyncio.Task
    ) -> tuple[PersistResult | None, bool]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + PERSIST_TIMEOUT_SECONDS
        was_cancelled = False
        while not task.done():
            remaining = deadline - loop.time()
            if remaining <= 0:
                logger.warning(
                    "Chat persistence exceeded %.1fs; continuing in background",
                    PERSIST_TIMEOUT_SECONDS,
                )
                task.add_done_callback(_log_background_persist_task)
                return None, was_cancelled
            try:
                await asyncio.wait_for(
                    asyncio.shield(task), timeout=remaining
                )
            except TimeoutError:
                continue
            except asyncio.CancelledError:
                was_cancelled = True
                continue

        if task.cancelled():
            return None, was_cancelled
        exc = task.exception()
        if exc is not None:
            logger.error(
                "Chat persistence task raised unexpectedly", exc_info=exc
            )
            return None, was_cancelled
        return task.result(), was_cancelled

    async def _persist_and_wait(
        self,
        plan: ChatStart,
        outcome: ChatOutcome,
    ) -> PersistResult | None:
        task = asyncio.create_task(self._persist_outcome(plan, outcome))
        result, was_cancelled = await self._await_task_bounded(task)
        if was_cancelled:
            raise asyncio.CancelledError
        return result

    async def _persist_on_disconnect(
        self,
        plan: ChatStart,
        outcome: ChatOutcome,
    ) -> None:
        task = asyncio.create_task(self._persist_outcome(plan, outcome))
        await self._await_task_bounded(task)

    @staticmethod
    def _done_event(
        plan: ChatStart,
        outcome: ChatOutcome,
        result: PersistResult,
    ) -> dict:
        citation_status = (
            result.citation_status.value
            if result.status == AttemptStatus.ANSWERED
            and result.citation_status is not None
            else None
        )
        return {
            "event": "done",
            "data": {
                "assistant_message_id": (
                    str(result.assistant_message_id)
                    if result.assistant_message_id is not None
                    else None
                ),
                "answer_attempt_id": str(plan.answer_attempt_uuid),
                "status": result.status.value,
                "finish_reason": outcome.finish_reason,
                "citation_status": citation_status,
            },
        }

    async def stream_events(
        self, plan: ChatStart
    ) -> AsyncIterator[dict]:
        state = _StreamState()
        persist_started = False
        finalized = False

        try:
            yield {
                "event": "start",
                "data": {
                    "conversation_id": str(plan.conversation_uuid),
                    "user_message_id": str(plan.user_message_uuid),
                    "answer_attempt_id": str(plan.answer_attempt_uuid),
                },
            }
            yield {
                "event": "evidence",
                "data": {"items": evidence_payload(plan.selected_evidence)},
            }

            if plan.refusal:
                state.answer_text = REFUSAL_TEXT
                yield {"event": "token", "data": {"text": REFUSAL_TEXT}}
                outcome = ChatOutcome(
                    answer_text=REFUSAL_TEXT,
                    status=AttemptStatus.REFUSED,
                    error_code=None,
                    finish_reason=None,
                )
                persist_started = True
                result = await self._persist_and_wait(plan, outcome)
                finalized = True
                if result is None:
                    result = PersistResult(
                        assistant_message_id=None,
                        status=AttemptStatus.FAILED,
                        citation_status=None,
                        error_code=ChatErrorCode.CHAT_PERSIST_FAILED.value,
                        persisted=False,
                    )
                    yield {
                        "event": "error",
                        "data": {
                            "code": ChatErrorCode.CHAT_PERSIST_FAILED.value,
                            "retryable": False,
                        },
                    }
                elif not result.persisted:
                    yield {
                        "event": "error",
                        "data": {
                            "code": ChatErrorCode.CHAT_PERSIST_FAILED.value,
                            "retryable": False,
                        },
                    }
                yield self._done_event(plan, outcome, result)
                return

            provider_error: tuple[str, bool] | None = None
            if plan.provider_stream is None:
                provider_error = (
                    ChatErrorCode.LLM_NOT_CONFIGURED.value,
                    False,
                )
            else:
                try:
                    async for chunk in plan.provider_stream:
                        if chunk.text:
                            state.answer_text += chunk.text
                            yield {
                                "event": "token",
                                "data": {"text": chunk.text},
                            }
                        if chunk.finish_reason is not None:
                            state.finish_reason = chunk.finish_reason
                        if chunk.input_tokens is not None:
                            state.input_tokens = chunk.input_tokens
                        if chunk.output_tokens is not None:
                            state.output_tokens = chunk.output_tokens
                except asyncio.CancelledError:
                    raise
                except LLMProviderError as exc:
                    provider_error = (exc.error_code, exc.retryable)
                except LLMNotConfiguredError as exc:
                    provider_error = (exc.error_code, False)
                except Exception:
                    logger.exception(
                        "Unexpected generation failure for attempt %s",
                        plan.answer_attempt_uuid,
                    )
                    provider_error = (
                        ChatErrorCode.CHAT_INTERNAL_ERROR.value,
                        False,
                    )

            if provider_error is None:
                if state.finish_reason == "content_filter":
                    provider_error = (
                        ChatErrorCode.LLM_CONTENT_FILTERED.value,
                        False,
                    )
                elif state.finish_reason is None:
                    provider_error = (
                        ChatErrorCode.LLM_INCOMPLETE_STREAM.value,
                        True,
                    )
                elif not state.answer_text.strip():
                    provider_error = (
                        ChatErrorCode.LLM_EMPTY_RESPONSE.value,
                        False,
                    )

            if provider_error is not None:
                code, retryable = provider_error
                status = (
                    AttemptStatus.INCOMPLETE
                    if state.answer_text.strip()
                    else AttemptStatus.FAILED
                )
                outcome = ChatOutcome(
                    answer_text=state.answer_text,
                    status=status,
                    error_code=code,
                    finish_reason=state.finish_reason,
                    input_tokens=state.input_tokens,
                    output_tokens=state.output_tokens,
                )
                yield {
                    "event": "error",
                    "data": {"code": code, "retryable": retryable},
                }
                persist_started = True
                result = await self._persist_and_wait(plan, outcome)
                finalized = True
                if result is None:
                    result = PersistResult(
                        assistant_message_id=None,
                        status=AttemptStatus.FAILED,
                        citation_status=None,
                        error_code=ChatErrorCode.CHAT_PERSIST_FAILED.value,
                        persisted=False,
                    )
                    yield {
                        "event": "error",
                        "data": {
                            "code": ChatErrorCode.CHAT_PERSIST_FAILED.value,
                            "retryable": False,
                        },
                    }
                elif not result.persisted:
                    yield {
                        "event": "error",
                        "data": {
                            "code": ChatErrorCode.CHAT_PERSIST_FAILED.value,
                            "retryable": False,
                        },
                    }
                yield self._done_event(plan, outcome, result)
                return

            outcome = ChatOutcome(
                answer_text=state.answer_text,
                status=AttemptStatus.ANSWERED,
                error_code=None,
                finish_reason=state.finish_reason,
                input_tokens=state.input_tokens,
                output_tokens=state.output_tokens,
            )
            persist_started = True
            result = await self._persist_and_wait(plan, outcome)
            finalized = True
            if result is None:
                result = PersistResult(
                    assistant_message_id=None,
                    status=AttemptStatus.FAILED,
                    citation_status=None,
                    error_code=ChatErrorCode.CHAT_PERSIST_FAILED.value,
                    persisted=False,
                )
                yield {
                    "event": "error",
                    "data": {
                        "code": ChatErrorCode.CHAT_PERSIST_FAILED.value,
                        "retryable": False,
                    },
                }
            elif not result.persisted:
                yield {
                    "event": "error",
                    "data": {
                        "code": ChatErrorCode.CHAT_PERSIST_FAILED.value,
                        "retryable": False,
                    },
                }
            yield self._done_event(plan, outcome, result)
        except (asyncio.CancelledError, GeneratorExit):
            if not persist_started and not finalized:
                status = (
                    AttemptStatus.INCOMPLETE
                    if state.answer_text.strip()
                    else AttemptStatus.FAILED
                )
                outcome = ChatOutcome(
                    answer_text=state.answer_text,
                    status=status,
                    error_code=ChatErrorCode.CLIENT_DISCONNECTED.value,
                    finish_reason=state.finish_reason,
                    input_tokens=state.input_tokens,
                    output_tokens=state.output_tokens,
                )
                try:
                    await self._persist_on_disconnect(plan, outcome)
                except Exception:
                    logger.warning(
                        "Disconnected chat persistence cleanup failed for "
                        "attempt %s",
                        plan.answer_attempt_uuid,
                        exc_info=True,
                    )
            raise
        finally:
            if plan.provider_stream is not None:
                aclose = getattr(plan.provider_stream, "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except BaseException:
                        pass
