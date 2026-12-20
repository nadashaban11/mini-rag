import uuid
from collections import defaultdict
from collections.abc import Callable, Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from ..core.exceptions import (
    ConversationNotFoundError,
    InvalidProjectIdError,
    ProjectNotFoundError,
)
from ..models import AnswerAttempt, AnswerCitation, Conversation, Message
from ..repositories import (
    AnswerAttemptRepository,
    AnswerCitationRepository,
    ConversationRepository,
    MessageRepository,
    ProjectRepository,
)
from ..schemas.history import (
    ConversationHistoryResponse,
    ConversationListResponse,
    ConversationSummaryResponse,
    HistoryCitationResponse,
    HistoryMessageResponse,
    HistoryTurnResponse,
)
from .file_service import FileService


def _message_response(message: Message | None) -> HistoryMessageResponse | None:
    if message is None:
        return None
    return HistoryMessageResponse(
        id=message.id,
        position=message.position,
        role=message.role.value if hasattr(message.role, "value") else message.role,
        content=message.content,
        created_at=message.created_at,
        sources=message.sources,
    )


def _citation_response(citation: AnswerCitation) -> HistoryCitationResponse:
    return HistoryCitationResponse(
        marker=citation.marker,
        citation_order=citation.citation_order,
        chunk_id=citation.chunk_uuid,
        title=citation.title,
        url=citation.url,
        locator=citation.locator,
        chunk_text=citation.chunk_text,
    )


def build_history_turns(
    attempts: Sequence[AnswerAttempt],
    messages: Sequence[Message],
    citations: Sequence[AnswerCitation],
) -> list[HistoryTurnResponse]:
    messages_by_id = {message.id: message for message in messages}
    citations_by_attempt: dict[uuid.UUID, list[AnswerCitation]] = defaultdict(list)
    for citation in citations:
        citations_by_attempt[citation.attempt_uuid].append(citation)

    turns: list[tuple[int, HistoryTurnResponse]] = []
    for attempt in attempts:
        user_message = messages_by_id.get(attempt.user_message_uuid)
        assistant_message = (
            messages_by_id.get(attempt.assistant_message_uuid)
            if attempt.assistant_message_uuid is not None
            else None
        )
        attempt_citations = sorted(
            citations_by_attempt[attempt.id],
            key=lambda citation: citation.citation_order,
        )
        turn = HistoryTurnResponse(
            attempt_id=attempt.id,
            status=attempt.status,
            error_code=attempt.error_code,
            citation_status=attempt.citation_status,
            provider=attempt.provider,
            model_id=attempt.model_id,
            prompt_tokens=attempt.prompt_tokens,
            completion_tokens=attempt.completion_tokens,
            created_at=attempt.created_at,
            finished_at=attempt.finished_at,
            user_message=_message_response(user_message),
            assistant_message=_message_response(assistant_message),
            citations=[
                _citation_response(citation) for citation in attempt_citations
            ],
        )
        sort_position = (
            user_message.position if user_message is not None else 10**9
        )
        turns.append((sort_position, turn))

    turns.sort(
        key=lambda item: (
            item[0],
            item[1].created_at,
            str(item[1].attempt_id),
        )
    )
    return [turn for _, turn in turns]


class ConversationHistoryService:
    def __init__(
        self,
        session_factory: Callable[[], AsyncSession],
        file_service: FileService,
    ):
        self.session_factory = session_factory
        self.file_service = file_service

    async def list_conversations(
        self,
        project_id: str,
        limit: int = 20,
        offset: int = 0,
    ) -> ConversationListResponse:
        if not self.file_service.validate_project_id(project_id):
            raise InvalidProjectIdError()
        async with self.session_factory() as session:
            project = await ProjectRepository(session).get_by_project_id(project_id)
            if project is None:
                raise ProjectNotFoundError()
            rows = await ConversationRepository(session).list_by_project(
                project.id, limit=limit, offset=offset
            )
        return ConversationListResponse(
            project_id=project_id,
            limit=limit,
            offset=offset,
            conversations=[
                ConversationSummaryResponse(
                    conversation_id=conversation.id,
                    created_at=conversation.created_at,
                    summary=conversation.summary,
                    summary_through_position=(
                        conversation.summary_through_position
                    ),
                    message_count=message_count,
                )
                for conversation, message_count in rows
            ],
        )

    async def get_conversation(
        self,
        project_id: str,
        conversation_id: uuid.UUID,
    ) -> ConversationHistoryResponse:
        if not self.file_service.validate_project_id(project_id):
            raise InvalidProjectIdError()
        async with self.session_factory() as session:
            project = await ProjectRepository(session).get_by_project_id(project_id)
            if project is None:
                raise ProjectNotFoundError()
            conversation = await ConversationRepository(
                session
            ).get_by_id_and_project(conversation_id, project.id)
            if conversation is None:
                raise ConversationNotFoundError()
            messages = await MessageRepository(session).get_by_conversation(
                conversation_id
            )
            attempts = await AnswerAttemptRepository(
                session
            ).get_by_conversation(conversation_id)
            citations = await AnswerCitationRepository(
                session
            ).get_by_attempts([attempt.id for attempt in attempts])
        return ConversationHistoryResponse(
            conversation_id=conversation.id,
            project_id=project_id,
            created_at=conversation.created_at,
            summary=conversation.summary,
            summary_through_position=conversation.summary_through_position,
            turns=build_history_turns(attempts, messages, citations),
        )
