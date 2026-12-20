import unittest
import uuid

from sqlalchemy.dialects import postgresql

from mini_rag.models import Conversation, Message, MessageRole
from mini_rag.repositories.conversation import ConversationRepository
from mini_rag.repositories.message import MessageRepository


class FakeScalarResult:
    def __init__(self, value):
        self._value = value

    def scalar_one_or_none(self):
        return self._value

    def scalars(self):
        return self

    def all(self):
        return list(self._value)


class FakeSession:
    def __init__(self, result_value=None):
        self.result_value = result_value
        self.statements = []
        self.added = []
        self.flushed = False

    async def execute(self, statement):
        self.statements.append(statement)
        return FakeScalarResult(self.result_value)

    def add(self, obj):
        self.added.append(obj)

    def add_all(self, objs):
        self.added.extend(objs)

    async def flush(self):
        self.flushed = True


class ConversationRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_by_id_and_project_is_scoped_to_project(self) -> None:
        conversation = Conversation(project_uuid=uuid.uuid4())
        session = FakeSession(conversation)
        repo = ConversationRepository(session)

        found = await repo.get_by_id_and_project(
            uuid.uuid4(), conversation.project_uuid
        )

        self.assertIs(found, conversation)
        sql = str(
            session.statements[0].compile(dialect=postgresql.dialect())
        )
        self.assertIn("conversations.id", sql)
        self.assertIn("conversations.project_uuid", sql)
        self.assertIn("AND", sql)

    async def test_get_by_id_for_update_locks_row(self) -> None:
        session = FakeSession()
        repo = ConversationRepository(session)

        await repo.get_by_id_for_update(uuid.uuid4())

        sql = str(
            session.statements[0].compile(dialect=postgresql.dialect())
        )
        self.assertIn("conversations.id", sql)
        self.assertIn("FOR UPDATE", sql)

    async def test_add_flushes(self) -> None:
        session = FakeSession()
        repo = ConversationRepository(session)
        conversation = Conversation(project_uuid=uuid.uuid4())

        result = await repo.add(conversation)

        self.assertIs(result, conversation)
        self.assertEqual(session.added, [conversation])
        self.assertTrue(session.flushed)

    async def test_list_by_project_counts_messages_and_paginates(self) -> None:
        conversation = Conversation(project_uuid=uuid.uuid4())
        session = FakeSession([(conversation, 3)])
        repo = ConversationRepository(session)

        rows = await repo.list_by_project(
            conversation.project_uuid, limit=10, offset=5
        )

        self.assertEqual(rows, [(conversation, 3)])
        sql = str(
            session.statements[0].compile(dialect=postgresql.dialect())
        )
        self.assertIn("count(messages.id)", sql)
        self.assertIn("conversations.project_uuid", sql)
        self.assertIn("ORDER BY conversations.created_at DESC", sql)
        self.assertIn("LIMIT", sql)
        self.assertIn("OFFSET", sql)


class MessageRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_by_conversation_orders_by_position(self) -> None:
        messages = [
            Message(position=0, role=MessageRole.USER, content="hi"),
            Message(position=1, role=MessageRole.ASSISTANT, content="hello"),
        ]
        session = FakeSession(messages)
        repo = MessageRepository(session)

        found = await repo.get_by_conversation(uuid.uuid4())

        self.assertEqual(found, messages)
        sql = str(
            session.statements[0].compile(dialect=postgresql.dialect())
        )
        self.assertIn("messages.conversation_uuid", sql)
        self.assertIn("ORDER BY messages.position", sql)

    async def test_add_many_flushes_and_returns_count(self) -> None:
        session = FakeSession()
        repo = MessageRepository(session)
        messages = [
            Message(position=0, role=MessageRole.USER, content="hi"),
            Message(position=1, role=MessageRole.ASSISTANT, content="hello"),
        ]

        count = await repo.add_many(messages)

        self.assertEqual(count, 2)
        self.assertEqual(session.added, messages)
        self.assertTrue(session.flushed)
