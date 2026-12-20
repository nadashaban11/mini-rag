import unittest
import uuid
from datetime import datetime, timezone

from mini_rag.core.exceptions import (
    ConversationNotFoundError,
    InvalidProjectIdError,
    ProjectNotFoundError,
)
from mini_rag.models import (
    AnswerAttempt,
    AnswerCitation,
    Conversation,
    Message,
    MessageRole,
    Project,
)
from mini_rag.schemas.history import HistoryMessageResponse
from mini_rag.services.history_service import (
    ConversationHistoryService,
    build_history_turns,
)


class FakeResult:
    def __init__(self, scalar=None, scalars=None, rows=None):
        self._scalar = scalar
        self._scalars = list(scalars or [])
        self._rows = list(rows or [])

    def scalar_one_or_none(self):
        return self._scalar

    def scalars(self):
        return self

    def all(self):
        if self._rows:
            return list(self._rows)
        return list(self._scalars)


class FakeSession:
    def __init__(self, results):
        self.results = list(results)
        self.statements = []
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.closed = True

    async def execute(self, statement):
        self.statements.append(statement)
        if not self.results:
            raise AssertionError("Unexpected execute call")
        return self.results.pop(0)


class FakeSessionFactory:
    def __init__(self, sessions):
        self.sessions = list(sessions)
        self.created = []

    def __call__(self):
        session = self.sessions.pop(0)
        self.created.append(session)
        return session


class FakeFileService:
    def validate_project_id(self, project_id):
        return project_id == "proj"


def make_project() -> Project:
    return Project(id=uuid.uuid4(), project_id="proj")


def message(
    conversation_id: uuid.UUID,
    position: int,
    role: MessageRole,
    content: str,
) -> Message:
    return Message(
        id=uuid.uuid4(),
        conversation_uuid=conversation_id,
        position=position,
        role=role.value,
        content=content,
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


class HistoryTurnMappingTests(unittest.TestCase):
    def test_maps_attempts_messages_and_citations(self) -> None:
        conversation_id = uuid.uuid4()
        user = message(conversation_id, 0, MessageRole.USER, "question")
        assistant = message(conversation_id, 1, MessageRole.ASSISTANT, "answer")
        assistant.sources = [
            {"marker": "S1", "title": "doc.pdf", "url": None}
        ]
        attempt = AnswerAttempt(
            id=uuid.uuid4(),
            conversation_uuid=conversation_id,
            user_message_uuid=user.id,
            assistant_message_uuid=assistant.id,
            status="answered",
            citation_status="verified",
            provider="openai",
            model_id="gpt-test",
            prompt_tokens=10,
            completion_tokens=5,
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            finished_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
        )
        chunk_id = uuid.uuid4()
        citations = [
            AnswerCitation(
                id=uuid.uuid4(),
                attempt_uuid=attempt.id,
                chunk_uuid=chunk_id,
                marker="S2",
                citation_order=2,
                chunk_text="second",
                title="b.pdf",
                locator="page 2",
            ),
            AnswerCitation(
                id=uuid.uuid4(),
                attempt_uuid=attempt.id,
                chunk_uuid=chunk_id,
                marker="S1",
                citation_order=1,
                chunk_text="first",
                title="a.pdf",
                locator="page 1",
            ),
        ]

        turns = build_history_turns([attempt], [assistant, user], citations)

        self.assertEqual(len(turns), 1)
        turn = turns[0]
        self.assertEqual(turn.attempt_id, attempt.id)
        self.assertEqual(turn.status, "answered")
        self.assertEqual(turn.citation_status, "verified")
        self.assertEqual(turn.user_message.content, "question")
        self.assertEqual(turn.assistant_message.content, "answer")
        self.assertEqual(turn.assistant_message.sources, assistant.sources)
        self.assertEqual([c.marker for c in turn.citations], ["S1", "S2"])
        self.assertEqual(turn.citations[0].chunk_id, chunk_id)

    def test_orders_turns_by_user_message_position_and_handles_failed_attempt(self) -> None:
        conversation_id = uuid.uuid4()
        user_second = message(conversation_id, 2, MessageRole.USER, "second")
        user_first = message(conversation_id, 0, MessageRole.USER, "first")
        failed = AnswerAttempt(
            id=uuid.uuid4(),
            conversation_uuid=conversation_id,
            user_message_uuid=user_second.id,
            status="failed",
            error_code="llm_provider_error",
            citation_status="pending",
            created_at=datetime(2026, 1, 1, 0, 0, 2, tzinfo=timezone.utc),
        )
        answered = AnswerAttempt(
            id=uuid.uuid4(),
            conversation_uuid=conversation_id,
            user_message_uuid=user_first.id,
            status="refused",
            citation_status="pending",
            created_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
        )

        turns = build_history_turns(
            [failed, answered], [user_second, user_first], []
        )

        self.assertEqual([t.user_message.content for t in turns], ["first", "second"])
        self.assertIsNone(turns[0].assistant_message)
        self.assertIsNone(turns[1].assistant_message)
        self.assertEqual(turns[1].error_code, "llm_provider_error")


class HistoryServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_list_conversations_returns_summaries_and_counts(self) -> None:
        project = make_project()
        first = Conversation(
            id=uuid.uuid4(),
            project_uuid=project.id,
            summary="summary",
            summary_through_position=4,
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        session = FakeSession(
            [
                FakeResult(scalar=project),
                FakeResult(rows=[(first, 5)]),
            ]
        )
        factory = FakeSessionFactory([session])
        service = ConversationHistoryService(factory, FakeFileService())

        response = await service.list_conversations("proj", limit=10, offset=2)

        self.assertEqual(response.project_id, "proj")
        self.assertEqual(response.limit, 10)
        self.assertEqual(response.offset, 2)
        self.assertEqual(len(response.conversations), 1)
        summary = response.conversations[0]
        self.assertEqual(summary.conversation_id, first.id)
        self.assertEqual(summary.summary, "summary")
        self.assertEqual(summary.summary_through_position, 4)
        self.assertEqual(summary.message_count, 5)
        self.assertTrue(session.closed)

    async def test_list_conversations_rejects_invalid_project_before_db(self) -> None:
        factory = FakeSessionFactory([])
        service = ConversationHistoryService(factory, FakeFileService())

        with self.assertRaises(InvalidProjectIdError):
            await service.list_conversations("bad id")
        self.assertEqual(factory.created, [])

    async def test_list_conversations_missing_project_raises_not_found(self) -> None:
        session = FakeSession([FakeResult(scalar=None)])
        service = ConversationHistoryService(
            FakeSessionFactory([session]), FakeFileService()
        )

        with self.assertRaises(ProjectNotFoundError):
            await service.list_conversations("proj")
        self.assertTrue(session.closed)

    async def test_get_conversation_returns_ordered_history(self) -> None:
        project = make_project()
        conversation = Conversation(
            id=uuid.uuid4(),
            project_uuid=project.id,
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        user = message(conversation.id, 0, MessageRole.USER, "question")
        assistant = message(conversation.id, 1, MessageRole.ASSISTANT, "answer")
        attempt = AnswerAttempt(
            id=uuid.uuid4(),
            conversation_uuid=conversation.id,
            user_message_uuid=user.id,
            assistant_message_uuid=assistant.id,
            status="answered",
            citation_status="verified",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        citation = AnswerCitation(
            id=uuid.uuid4(),
            attempt_uuid=attempt.id,
            chunk_uuid=uuid.uuid4(),
            marker="S1",
            citation_order=1,
            chunk_text="source",
        )
        session = FakeSession(
            [
                FakeResult(scalar=project),
                FakeResult(scalar=conversation),
                FakeResult(scalars=[assistant, user]),
                FakeResult(scalars=[attempt]),
                FakeResult(scalars=[citation]),
            ]
        )
        service = ConversationHistoryService(
            FakeSessionFactory([session]), FakeFileService()
        )

        response = await service.get_conversation("proj", conversation.id)

        self.assertEqual(response.conversation_id, conversation.id)
        self.assertEqual(response.project_id, "proj")
        self.assertEqual(len(response.turns), 1)
        self.assertEqual(response.turns[0].user_message.content, "question")
        self.assertEqual(response.turns[0].assistant_message.content, "answer")
        self.assertEqual(response.turns[0].citations[0].marker, "S1")
        self.assertTrue(session.closed)

    async def test_get_conversation_missing_or_cross_project_raises_not_found(self) -> None:
        project = make_project()
        session = FakeSession(
            [FakeResult(scalar=project), FakeResult(scalar=None)]
        )
        service = ConversationHistoryService(
            FakeSessionFactory([session]), FakeFileService()
        )

        with self.assertRaises(ConversationNotFoundError):
            await service.get_conversation("proj", uuid.uuid4())
        self.assertTrue(session.closed)
