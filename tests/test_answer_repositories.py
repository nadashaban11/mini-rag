import unittest
import uuid

from sqlalchemy.dialects import postgresql

from mini_rag.models import (
    AnswerAttempt,
    AnswerAttemptEvidence,
    AnswerCitation,
)
from mini_rag.repositories.answers import (
    AnswerAttemptRepository,
    AnswerCitationRepository,
    AnswerEvidenceRepository,
)
from mini_rag.repositories.message import MessageRepository


class FakeResult:
    def __init__(self, scalar=None, scalars=None):
        self._scalar = scalar
        self._scalars = list(scalars or [])

    def scalar_one_or_none(self):
        return self._scalar

    def scalars(self):
        return self

    def all(self):
        return list(self._scalars)


class FakeSession:
    def __init__(self, result=None):
        self.result = result or FakeResult()
        self.statements = []
        self.added = []
        self.flushed = False

    async def execute(self, statement):
        self.statements.append(statement)
        return self.result

    def add(self, obj):
        self.added.append(obj)

    def add_all(self, objs):
        self.added.extend(objs)

    async def flush(self):
        self.flushed = True


class AnswerAttemptRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_add_flushes(self) -> None:
        session = FakeSession()
        repo = AnswerAttemptRepository(session)
        attempt = AnswerAttempt(
            conversation_uuid=uuid.uuid4(),
            user_message_uuid=uuid.uuid4(),
        )

        result = await repo.add(attempt)

        self.assertIs(result, attempt)
        self.assertEqual(session.added, [attempt])
        self.assertTrue(session.flushed)

    async def test_get_by_id_filters_attempt_id(self) -> None:
        attempt = AnswerAttempt(
            conversation_uuid=uuid.uuid4(),
            user_message_uuid=uuid.uuid4(),
        )
        session = FakeSession(FakeResult(scalar=attempt))
        repo = AnswerAttemptRepository(session)

        found = await repo.get_by_id(uuid.uuid4())

        self.assertIs(found, attempt)
        sql = str(session.statements[0].compile(dialect=postgresql.dialect()))
        self.assertIn("answer_attempts.id", sql)

    async def test_get_by_conversation_orders_attempts(self) -> None:
        attempts = [
            AnswerAttempt(
                conversation_uuid=uuid.uuid4(),
                user_message_uuid=uuid.uuid4(),
            )
        ]
        session = FakeSession(FakeResult(scalars=attempts))
        repo = AnswerAttemptRepository(session)

        found = await repo.get_by_conversation(uuid.uuid4())

        self.assertEqual(found, attempts)
        sql = str(session.statements[0].compile(dialect=postgresql.dialect()))
        self.assertIn("answer_attempts.conversation_uuid", sql)
        self.assertIn("ORDER BY answer_attempts.created_at", sql)


class AnswerEvidenceRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_add_many_flushes(self) -> None:
        session = FakeSession()
        repo = AnswerEvidenceRepository(session)
        evidence = [
            AnswerAttemptEvidence(attempt_uuid=uuid.uuid4(), final_rank=0)
        ]

        count = await repo.add_many(evidence)

        self.assertEqual(count, 1)
        self.assertEqual(session.added, evidence)
        self.assertTrue(session.flushed)

    async def test_get_selected_filters_selected_and_orders(self) -> None:
        session = FakeSession(FakeResult(scalars=[]))
        repo = AnswerEvidenceRepository(session)

        await repo.get_selected_by_attempt(uuid.uuid4())

        sql = str(session.statements[0].compile(dialect=postgresql.dialect()))
        self.assertIn("answer_attempt_evidence.selected_for_prompt IS true", sql)
        self.assertIn("ORDER BY answer_attempt_evidence.final_rank", sql)


class AnswerCitationRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_by_attempt_orders_by_citation_order(self) -> None:
        session = FakeSession(FakeResult(scalars=[]))
        repo = AnswerCitationRepository(session)

        await repo.get_by_attempt(uuid.uuid4())

        sql = str(session.statements[0].compile(dialect=postgresql.dialect()))
        self.assertIn("answer_citations.attempt_uuid", sql)
        self.assertIn("ORDER BY answer_citations.citation_order", sql)

    async def test_get_by_attempts_filters_and_orders(self) -> None:
        citations = [
            AnswerCitation(
                attempt_uuid=uuid.uuid4(),
                marker="S1",
                citation_order=1,
                chunk_text="text",
            )
        ]
        session = FakeSession(FakeResult(scalars=citations))
        repo = AnswerCitationRepository(session)

        found = await repo.get_by_attempts([citations[0].attempt_uuid])

        self.assertEqual(found, citations)
        sql = str(session.statements[0].compile(dialect=postgresql.dialect()))
        self.assertIn("answer_citations.attempt_uuid IN", sql)
        self.assertIn("ORDER BY answer_citations.attempt_uuid", sql)

    async def test_get_by_attempts_skips_query_when_empty(self) -> None:
        session = FakeSession()
        repo = AnswerCitationRepository(session)

        self.assertEqual(await repo.get_by_attempts([]), [])
        self.assertEqual(session.statements, [])

    async def test_add_many_flushes(self) -> None:
        session = FakeSession()
        repo = AnswerCitationRepository(session)
        citations = [
            AnswerCitation(
                attempt_uuid=uuid.uuid4(),
                marker="S1",
                citation_order=1,
                chunk_text="text",
            )
        ]

        count = await repo.add_many(citations)

        self.assertEqual(count, 1)
        self.assertTrue(session.flushed)


class HistoryFilteringTests(unittest.IsolatedAsyncioTestCase):
    async def test_history_only_includes_successful_attempt_messages(self) -> None:
        session = FakeSession(FakeResult(scalars=[]))
        repo = MessageRepository(session)

        await repo.get_history_by_conversation(uuid.uuid4())

        sql = str(session.statements[0].compile(dialect=postgresql.dialect()))
        self.assertIn("EXISTS", sql)
        self.assertIn("answer_attempts", sql)
        self.assertIn("answer_attempts.status IN", sql)
        self.assertIn("messages.role IN", sql)
        self.assertIn("ORDER BY messages.position", sql)
