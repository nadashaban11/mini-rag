import unittest
import uuid

from mini_rag.core.config import Settings
from mini_rag.core.exceptions import LLMProviderError
from mini_rag.models import Conversation, Message, MessageRole
from mini_rag.services.compaction import (
    CompactionService,
    build_summary_prompt,
    group_into_turns,
)

CONVERSATION_ID = uuid.uuid4()


def make_settings(**overrides) -> Settings:
    values = dict(
        FILE_ALLOWED_TYPES=["application/pdf", "text/plain"],
        FILE_MAX_SIZE=10,
        FILE_DEFAULT_CHUNK_SIZE=524288,
        POSTGRES_USER="postgres",
        POSTGRES_PASSWORD="password",
        POSTGRES_DB="mini_rag",
        GENERATION_MODEL_ID="gpt-test",
        EMBEDDING_MODEL_ID="embed-test",
        EMBEDDING_SIZE=2048,
    )
    values.update(overrides)
    return Settings(_env_file=None, **values)


def make_message(position: int, content: str) -> Message:
    role = MessageRole.USER if position % 2 == 0 else MessageRole.ASSISTANT
    return Message(
        conversation_uuid=CONVERSATION_ID,
        position=position,
        role=role,
        content=content,
    )


def make_conversation(**overrides) -> Conversation:
    values = dict(
        id=CONVERSATION_ID,
        project_uuid=uuid.uuid4(),
    )
    values.update(overrides)
    return Conversation(**values)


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
    def __init__(self, results):
        self._results = list(results)
        self.statements = []
        self.committed = False
        self.rolled_back = False

    async def execute(self, statement):
        self.statements.append(statement)
        return self._results.pop(0)

    async def commit(self):
        self.committed = True

    async def rollback(self):
        self.rolled_back = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class FakeSessionFactory:
    def __init__(self, sessions):
        self._sessions = list(sessions)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self._sessions.pop(0)


class FakeGenerationLLM:
    def __init__(self, responses=None, error=None):
        self.responses = list(responses or [])
        self.error = error
        self.calls = []

    async def generate_text(
        self,
        prompt,
        chat_history=None,
        max_output_tokens=None,
        temperature=None,
    ):
        self.calls.append(
            {"prompt": prompt, "max_output_tokens": max_output_tokens}
        )
        if self.error is not None:
            raise self.error
        return self.responses.pop(0)


class CompactionPureFunctionTests(unittest.TestCase):
    def test_groups_user_assistant_pairs_into_turns(self) -> None:
        messages = [
            make_message(0, "q1"),
            make_message(1, "a1"),
            make_message(2, "q2"),
            make_message(3, "a2"),
        ]

        turns = group_into_turns(messages)

        self.assertEqual(
            [[m.position for m in turn] for turn in turns],
            [[0, 1], [2, 3]],
        )

    def test_summary_prompt_contains_existing_summary_and_messages(self) -> None:
        prompt = build_summary_prompt(
            "older facts", [make_message(0, "question?"), make_message(1, "answer.")]
        )

        self.assertIn("older facts", prompt)
        self.assertIn("User: question?", prompt)
        self.assertIn("Assistant: answer.", prompt)

    def test_chunking_respects_turn_boundaries_and_budget(self) -> None:
        service = CompactionService(
            session_factory=FakeSessionFactory([]),
            generation_llm=FakeGenerationLLM(),
            settings=make_settings(CHAT_COMPACTION_CHUNK_TOKENS=10),
        )
        messages = [make_message(i, "xxxx") for i in range(6)]

        chunks = service.split_into_chunks(messages)

        self.assertEqual(
            [[m.position for m in chunk] for chunk in chunks],
            [[0, 1], [2, 3], [4, 5]],
        )

    def test_recent_window_returns_newest_keep_messages(self) -> None:
        service = CompactionService(
            session_factory=FakeSessionFactory([]),
            generation_llm=FakeGenerationLLM(),
            settings=make_settings(
                CHAT_COMPACTION_TRIGGER_MESSAGES=10,
                CHAT_COMPACTION_KEEP_MESSAGES=2,
            ),
        )
        messages = [make_message(i, str(i)) for i in range(5)]

        window = service.recent_window(messages)

        self.assertEqual([m.position for m in window], [3, 4])


class CompactionServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_below_threshold_does_not_compact(self) -> None:
        conversation = make_conversation()
        messages = [make_message(i, str(i)) for i in range(3)]
        factory = FakeSessionFactory(
            [
                FakeSession(
                    [FakeResult(scalar=conversation), FakeResult(scalars=messages)]
                )
            ]
        )
        llm = FakeGenerationLLM(responses=["unused"])
        service = CompactionService(
            session_factory=factory,
            generation_llm=llm,
            settings=make_settings(
                CHAT_COMPACTION_TRIGGER_MESSAGES=10,
                CHAT_COMPACTION_KEEP_MESSAGES=2,
            ),
        )

        compacted = await service.compact_if_needed(CONVERSATION_ID)

        self.assertFalse(compacted)
        self.assertEqual(llm.calls, [])
        self.assertEqual(factory.calls, 1)

    async def test_compacts_when_message_trigger_exceeded(self) -> None:
        conversation = make_conversation(
            summary="old summary", summary_through_position=None
        )
        messages = [
            make_message(i, word)
            for i, word in enumerate(["zero", "one", "two", "three", "four"])
        ]
        read_session = FakeSession(
            [FakeResult(scalar=conversation), FakeResult(scalars=messages)]
        )
        write_session = FakeSession([FakeResult(scalar=conversation)])
        factory = FakeSessionFactory([read_session, write_session])
        llm = FakeGenerationLLM(responses=["new summary"])
        service = CompactionService(
            session_factory=factory,
            generation_llm=llm,
            settings=make_settings(
                CHAT_COMPACTION_TRIGGER_MESSAGES=4,
                CHAT_COMPACTION_KEEP_MESSAGES=2,
                CHAT_COMPACTION_TRIGGER_TOKENS=100000,
                CHAT_COMPACTION_CHUNK_TOKENS=100000,
                CHAT_SUMMARY_MAX_TOKENS=321,
            ),
        )

        compacted = await service.compact_if_needed(CONVERSATION_ID)

        self.assertTrue(compacted)
        self.assertEqual(len(llm.calls), 1)
        prompt = llm.calls[0]["prompt"]
        self.assertIn("old summary", prompt)
        self.assertIn("zero", prompt)
        self.assertIn("two", prompt)
        self.assertNotIn("three", prompt)
        self.assertNotIn("four", prompt)
        self.assertEqual(llm.calls[0]["max_output_tokens"], 321)
        self.assertEqual(conversation.summary, "new summary")
        self.assertEqual(conversation.summary_through_position, 2)
        self.assertTrue(write_session.committed)

    async def test_compacts_when_token_trigger_exceeded(self) -> None:
        conversation = make_conversation()
        messages = [make_message(i, "x" * 100) for i in range(16)]
        read_session = FakeSession(
            [FakeResult(scalar=conversation), FakeResult(scalars=messages)]
        )
        write_session = FakeSession([FakeResult(scalar=conversation)])
        factory = FakeSessionFactory([read_session, write_session])
        llm = FakeGenerationLLM(responses=["summary"])
        service = CompactionService(
            session_factory=factory,
            generation_llm=llm,
            settings=make_settings(
                CHAT_COMPACTION_TRIGGER_MESSAGES=100,
                CHAT_COMPACTION_KEEP_MESSAGES=12,
                CHAT_COMPACTION_TRIGGER_TOKENS=20,
                CHAT_COMPACTION_CHUNK_TOKENS=100000,
            ),
        )

        compacted = await service.compact_if_needed(CONVERSATION_ID)

        self.assertTrue(compacted)
        self.assertEqual(conversation.summary_through_position, 3)
        self.assertTrue(write_session.committed)

    async def test_summarizes_incrementally_in_chunks(self) -> None:
        conversation = make_conversation()
        messages = [make_message(i, "xxxx") for i in range(7)]
        read_session = FakeSession(
            [FakeResult(scalar=conversation), FakeResult(scalars=messages)]
        )
        write_session = FakeSession([FakeResult(scalar=conversation)])
        factory = FakeSessionFactory([read_session, write_session])
        llm = FakeGenerationLLM(responses=["s1", "s2", "s3"])
        service = CompactionService(
            session_factory=factory,
            generation_llm=llm,
            settings=make_settings(
                CHAT_COMPACTION_TRIGGER_MESSAGES=10,
                CHAT_COMPACTION_KEEP_MESSAGES=1,
                CHAT_COMPACTION_TRIGGER_TOKENS=1,
                CHAT_COMPACTION_CHUNK_TOKENS=10,
                CHAT_COMPACTION_MAX_CHUNKS=8,
            ),
        )

        compacted = await service.compact_if_needed(CONVERSATION_ID)

        self.assertTrue(compacted)
        self.assertEqual(len(llm.calls), 3)
        self.assertIn("(none)", llm.calls[0]["prompt"])
        self.assertIn("s1", llm.calls[1]["prompt"])
        self.assertIn("s2", llm.calls[2]["prompt"])
        self.assertEqual(conversation.summary, "s3")
        self.assertEqual(conversation.summary_through_position, 5)

    async def test_over_chunk_cap_falls_back_without_calling_llm(self) -> None:
        conversation = make_conversation()
        messages = [make_message(i, "xxxx") for i in range(7)]
        factory = FakeSessionFactory(
            [
                FakeSession(
                    [FakeResult(scalar=conversation), FakeResult(scalars=messages)]
                )
            ]
        )
        llm = FakeGenerationLLM(responses=["unused"])
        service = CompactionService(
            session_factory=factory,
            generation_llm=llm,
            settings=make_settings(
                CHAT_COMPACTION_TRIGGER_MESSAGES=10,
                CHAT_COMPACTION_KEEP_MESSAGES=1,
                CHAT_COMPACTION_TRIGGER_TOKENS=1,
                CHAT_COMPACTION_CHUNK_TOKENS=10,
                CHAT_COMPACTION_MAX_CHUNKS=2,
            ),
        )

        compacted = await service.compact_if_needed(CONVERSATION_ID)

        self.assertFalse(compacted)
        self.assertEqual(llm.calls, [])
        self.assertEqual(factory.calls, 1)
        self.assertIsNone(conversation.summary)
        self.assertIsNone(conversation.summary_through_position)

    async def test_summarization_failure_falls_back_without_advancing(self) -> None:
        conversation = make_conversation(summary="kept")
        messages = [make_message(i, str(i)) for i in range(5)]
        factory = FakeSessionFactory(
            [
                FakeSession(
                    [FakeResult(scalar=conversation), FakeResult(scalars=messages)]
                )
            ]
        )
        llm = FakeGenerationLLM(error=LLMProviderError("provider down"))
        service = CompactionService(
            session_factory=factory,
            generation_llm=llm,
            settings=make_settings(
                CHAT_COMPACTION_TRIGGER_MESSAGES=4,
                CHAT_COMPACTION_KEEP_MESSAGES=2,
                CHAT_COMPACTION_TRIGGER_TOKENS=100000,
            ),
        )

        compacted = await service.compact_if_needed(CONVERSATION_ID)

        self.assertFalse(compacted)
        self.assertEqual(factory.calls, 1)
        self.assertEqual(conversation.summary, "kept")
        self.assertIsNone(conversation.summary_through_position)

    async def test_stale_watermark_discards_summary(self) -> None:
        stale_snapshot = make_conversation(
            summary="old summary", summary_through_position=None
        )
        messages = [make_message(i, str(i)) for i in range(5)]
        fresh_locked = make_conversation(
            summary="newer summary", summary_through_position=4
        )
        read_session = FakeSession(
            [FakeResult(scalar=stale_snapshot), FakeResult(scalars=messages)]
        )
        write_session = FakeSession([FakeResult(scalar=fresh_locked)])
        factory = FakeSessionFactory([read_session, write_session])
        llm = FakeGenerationLLM(responses=["stale summary"])
        service = CompactionService(
            session_factory=factory,
            generation_llm=llm,
            settings=make_settings(
                CHAT_COMPACTION_TRIGGER_MESSAGES=4,
                CHAT_COMPACTION_KEEP_MESSAGES=2,
                CHAT_COMPACTION_TRIGGER_TOKENS=100000,
            ),
        )

        compacted = await service.compact_if_needed(CONVERSATION_ID)

        self.assertFalse(compacted)
        self.assertEqual(fresh_locked.summary, "newer summary")
        self.assertEqual(fresh_locked.summary_through_position, 4)
        self.assertTrue(write_session.rolled_back)
        self.assertFalse(write_session.committed)
