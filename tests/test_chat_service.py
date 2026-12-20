import asyncio
import unittest
import uuid
from collections import deque
from unittest.mock import patch

from sqlalchemy.exc import IntegrityError

from mini_rag.core.config import Settings
from mini_rag.core.exceptions import (
    ChatError,
    ConversationNotFoundError,
    InvalidProjectIdError,
    LLMProviderError,
    ProjectNotFoundError,
)
from mini_rag.llm.interface import GenerationStreamChunk
from mini_rag.models import (
    AnswerAttempt,
    AnswerAttemptEvidence,
    AnswerCitation,
    AttemptStatus,
    CitationStatus,
    Chunk,
    Conversation,
    Message,
    MessageRole,
    Project,
    Resource,
)
from mini_rag.services.chat_prompt import REFUSAL_TEXT
from mini_rag.services.chat_service import (
    ChatOutcome,
    ChatService,
    ChatStart,
    PersistResult,
)
from mini_rag.services.evidence import SelectedEvidence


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
        EMBEDDING_SIZE=2,
    )
    values.update(overrides)
    return Settings(_env_file=None, **values)


class FakeResult:
    def __init__(
        self,
        scalar=None,
        scalar_one_value=None,
        scalars_list=None,
        rows=None,
        dynamic_scalar=None,
    ):
        self._scalar = scalar
        self._scalar_one = scalar_one_value
        self._scalars_list = scalars_list
        self._rows = rows
        self._dynamic_scalar = dynamic_scalar

    def scalar_one_or_none(self):
        if self._dynamic_scalar is not None:
            return self._dynamic_scalar()
        return self._scalar

    def scalar_one(self):
        return self._scalar_one

    def scalars(self):
        return self

    def all(self):
        if self._rows is not None:
            return list(self._rows)
        return list(self._scalars_list or [])


class FakeSession:
    def __init__(self, results=None, flush_errors=None):
        self._results = deque(results or [])
        self._flush_errors = deque(flush_errors or [])
        self.statements = []
        self.added = []
        self.committed = False
        self.rolled_back = False
        self.closed = False
        self.flush_calls = 0

    async def execute(self, statement):
        self.statements.append(statement)
        if not self._results:
            raise AssertionError("Unexpected execute call")
        return self._results.popleft()

    def add(self, obj):
        self.added.append(obj)

    def add_all(self, objs):
        self.added.extend(objs)

    async def flush(self):
        self.flush_calls += 1
        if self._flush_errors:
            error = self._flush_errors.popleft()
            if error is not None:
                raise error

    async def commit(self):
        self.committed = True

    async def rollback(self):
        self.rolled_back = True

    async def close(self):
        self.closed = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.rolled_back = True
        self.closed = True
        return False


class FakeSessionFactory:
    def __init__(self, sessions):
        self._sessions = deque(sessions)
        self.created = []

    def __call__(self):
        if not self._sessions:
            raise AssertionError("Unexpected session creation")
        session = self._sessions.popleft()
        self.created.append(session)
        return session


class FakeEmbeddingService:
    def __init__(self, embeddings=None, error=None):
        self.embeddings = embeddings if embeddings is not None else [[0.1, 0.2]]
        self.error = error
        self.calls = []

    async def embed_texts(self, texts):
        self.calls.append(list(texts))
        if self.error is not None:
            raise self.error
        return self.embeddings


class FakeCompactionService:
    def __init__(self, should_compact=False, keep=2):
        self.compacted = []
        self.history_calls = []
        self._should_compact = should_compact
        self.keep = keep

    async def compact_if_needed(self, conversation_uuid):
        self.compacted.append(conversation_uuid)
        return False

    def should_compact(self, messages):
        self.history_calls.append(list(messages))
        return self._should_compact

    def recent_window(self, messages):
        return list(messages[-self.keep :])


class FakeFileService:
    def validate_project_id(self, project_id):
        return bool(project_id) and " " not in project_id


class FakeStreamLLM:
    def __init__(self, chunks=None, sync_error=None):
        self.chunks = list(chunks or [])
        self.sync_error = sync_error
        self.calls = []

    def generate_text_stream(
        self,
        prompt,
        chat_history=None,
        max_output_tokens=None,
        temperature=None,
    ):
        self.calls.append(
            {
                "prompt": prompt,
                "chat_history": list(chat_history or []),
                "max_output_tokens": max_output_tokens,
                "temperature": temperature,
            }
        )
        if self.sync_error is not None:
            raise self.sync_error
        return self._stream()

    async def _stream(self):
        for index, chunk in enumerate(self.chunks):
            if isinstance(chunk, BaseException):
                raise chunk
            yield chunk
            if index == 0 and getattr(self, "stall_event", None) is not None:
                self.stall_event.set()
                await self.stall_event.wait()


def make_project() -> Project:
    return Project(id=uuid.uuid4(), project_id="proj")


def make_resource(project_uuid: uuid.UUID) -> Resource:
    return Resource(
        id=uuid.uuid4(),
        project_uuid=project_uuid,
        stored_filename="stored.pdf",
        original_filename="handbook.pdf",
        content_type="application/pdf",
        size=100,
    )


def make_chunk(resource_uuid: uuid.UUID, text="Policy text") -> Chunk:
    return Chunk(
        id=uuid.uuid4(),
        resource_uuid=resource_uuid,
        chunk_order=0,
        chunk_text=text,
        chunk_metadata={"page": 3},
        chunk_embedding=None,
    )


def make_selected_evidence(count: int = 1) -> list[SelectedEvidence]:
    items = []
    for index in range(1, count + 1):
        items.append(
            SelectedEvidence(
                marker=f"S{index}",
                chunk_uuid=uuid.uuid4(),
                source_id=uuid.uuid4(),
                title="handbook.pdf",
                url=None,
                locator=f"page {index}",
                text=f"Evidence text {index}",
                snippet=f"Evidence text {index}",
                vector_rank=index,
                final_rank=index,
            )
        )
    return items


def make_plan(
    selected=None,
    refusal=False,
    provider_stream=None,
    conversation_uuid=None,
    attempt_uuid=None,
    user_message_uuid=None,
    assistant_message_uuid=None,
) -> ChatStart:
    selected = selected if selected is not None else make_selected_evidence()
    return ChatStart(
        conversation_uuid=conversation_uuid or uuid.uuid4(),
        user_message_uuid=user_message_uuid or uuid.uuid4(),
        answer_attempt_uuid=attempt_uuid or uuid.uuid4(),
        assistant_message_uuid=assistant_message_uuid or uuid.uuid4(),
        query="What is the policy?",
        selected_evidence=selected,
        refusal=refusal,
        provider_stream=provider_stream,
    )


def make_service(factory, llm=None, embedding=None, compaction=None, settings=None):
    return ChatService(
        session_factory=factory,
        generation_llm=llm or FakeStreamLLM(),
        embedding_service=embedding or FakeEmbeddingService(),
        compaction_service=compaction or FakeCompactionService(),
        file_service=FakeFileService(),
        settings=settings or make_settings(),
    )


class PrepareChatTests(unittest.IsolatedAsyncioTestCase):
    async def test_prepare_chat_creates_conversation_attempt_evidence_and_plan(self) -> None:
        project = make_project()
        resource = make_resource(project.id)
        chunk = make_chunk(resource.id)
        session1 = FakeSession(
            [
                FakeResult(scalar=project),
                FakeResult(scalar_one_value=0),
            ]
        )
        session2 = FakeSession(
            [
                FakeResult(
                    scalar=Conversation(
                        id=uuid.uuid4(),
                        project_uuid=project.id,
                    )
                ),
                FakeResult(scalars_list=[]),
                FakeResult(rows=[(chunk, resource, 0.2)]),
                FakeResult(rows=[]),
            ]
        )
        factory = FakeSessionFactory([session1, session2])
        llm = FakeStreamLLM()
        embedding = FakeEmbeddingService()
        compaction = FakeCompactionService()
        service = make_service(
            factory, llm=llm, embedding=embedding, compaction=compaction
        )

        plan = await service.prepare_chat("proj", " What is the policy? ")

        self.assertFalse(plan.refusal)
        self.assertEqual(len(plan.selected_evidence), 1)
        evidence = plan.selected_evidence[0]
        self.assertEqual(evidence.marker, "S1")
        self.assertEqual(evidence.title, "handbook.pdf")
        self.assertEqual(evidence.locator, "page 3")
        self.assertEqual(evidence.text, "Policy text")

        user_messages = [o for o in session1.added if isinstance(o, Message)]
        attempts = [o for o in session1.added if isinstance(o, AnswerAttempt)]
        self.assertEqual(len(user_messages), 1)
        self.assertEqual(user_messages[0].content, " What is the policy? ")
        self.assertEqual(user_messages[0].role, MessageRole.USER.value)
        self.assertEqual(user_messages[0].position, 0)
        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0].status, AttemptStatus.RUNNING.value)
        self.assertEqual(attempts[0].provider, "openai")
        self.assertEqual(attempts[0].model_id, "gpt-test")
        self.assertEqual(attempts[0].prompt_version, "v1")
        self.assertEqual(attempts[0].retrieval_version, "hybrid-rrf-v1")
        self.assertTrue(session1.committed)
        self.assertTrue(session2.committed)
        self.assertTrue(session1.closed and session2.closed)

        evidence_rows = [
            o for o in session2.added if isinstance(o, AnswerAttemptEvidence)
        ]
        self.assertEqual(len(evidence_rows), 1)
        self.assertTrue(evidence_rows[0].selected_for_prompt)
        self.assertEqual(evidence_rows[0].chunk_uuid, chunk.id)

        self.assertEqual(compaction.compacted, [plan.conversation_uuid])
        self.assertEqual(embedding.calls, [[" What is the policy? "]])
        self.assertEqual(len(llm.calls), 1)
        call = llm.calls[0]
        self.assertEqual(call["prompt"], " What is the policy? ")
        self.assertEqual(call["chat_history"][0]["role"], "system")
        self.assertIn("[S1] handbook.pdf (page 3)", call["chat_history"][0]["content"])
        self.assertEqual(call["max_output_tokens"], 1000)
        self.assertEqual(call["temperature"], 0.1)

    async def test_prepare_chat_without_evidence_returns_refusal_plan(self) -> None:
        project = make_project()
        session1 = FakeSession(
            [FakeResult(scalar=project), FakeResult(scalar_one_value=0)]
        )
        session2 = FakeSession(
            [
                FakeResult(
                    scalar=Conversation(
                        id=uuid.uuid4(), project_uuid=project.id
                    )
                ),
                FakeResult(scalars_list=[]),
                FakeResult(rows=[]),
                FakeResult(rows=[]),
            ]
        )
        factory = FakeSessionFactory([session1, session2])
        llm = FakeStreamLLM()
        service = make_service(factory, llm=llm)

        plan = await service.prepare_chat("proj", "unanswerable")

        self.assertTrue(plan.refusal)
        self.assertEqual(plan.selected_evidence, [])
        self.assertIsNone(plan.provider_stream)
        self.assertEqual(llm.calls, [])
        self.assertTrue(session2.committed)

    async def test_prepare_chat_uses_summary_watermark_and_history(self) -> None:
        project = make_project()
        resource = make_resource(project.id)
        chunk = make_chunk(resource.id)
        conversation = Conversation(
            id=uuid.uuid4(),
            project_uuid=project.id,
            summary="Earlier summary",
            summary_through_position=1,
        )
        old = Message(
            conversation_uuid=conversation.id,
            position=1,
            role=MessageRole.USER.value,
            content="old",
        )
        recent_user = Message(
            conversation_uuid=conversation.id,
            position=2,
            role=MessageRole.USER.value,
            content="recent q",
        )
        recent_assistant = Message(
            conversation_uuid=conversation.id,
            position=3,
            role=MessageRole.ASSISTANT.value,
            content="recent a",
        )
        session1 = FakeSession(
            [
                FakeResult(scalar=project),
                FakeResult(scalar=conversation),
                FakeResult(scalar_one_value=4),
            ]
        )
        session2 = FakeSession(
            [
                FakeResult(scalar=conversation),
                FakeResult(scalars_list=[old, recent_user, recent_assistant]),
                FakeResult(rows=[(chunk, resource, 0.1)]),
                FakeResult(rows=[]),
            ]
        )
        factory = FakeSessionFactory([session1, session2])
        llm = FakeStreamLLM()
        compaction = FakeCompactionService(should_compact=False)
        service = make_service(
            factory, llm=llm, compaction=compaction
        )
        conversation_id = conversation.id

        plan = await service.prepare_chat(
            "proj", "new question", conversation_id=conversation_id
        )

        self.assertEqual(plan.conversation_uuid, conversation_id)
        self.assertEqual(session1.added[0].role, MessageRole.USER.value)
        messages_added = [o for o in session1.added if isinstance(o, Message)]
        self.assertEqual(len(messages_added), 1)
        call_history = llm.calls[0]["chat_history"]
        self.assertEqual(
            call_history,
            [
                {
                    "role": "system",
                    "content": call_history[0]["content"],
                },
                {"role": "user", "content": "recent q"},
                {"role": "assistant", "content": "recent a"},
            ],
        )
        self.assertIn("Earlier summary", call_history[0]["content"])
        self.assertNotIn("old", [item["content"] for item in call_history[1:]])

    async def test_prepare_chat_rejects_invalid_project_id_before_db(self) -> None:
        factory = FakeSessionFactory([])
        service = make_service(factory)

        with self.assertRaises(InvalidProjectIdError):
            await service.prepare_chat("bad id", "hi")

        self.assertEqual(factory.created, [])

    async def test_prepare_chat_missing_project_raises_404(self) -> None:
        session = FakeSession([FakeResult(scalar=None)])
        service = make_service(FakeSessionFactory([session]))

        with self.assertRaises(ProjectNotFoundError):
            await service.prepare_chat("missing", "hi")

        self.assertTrue(session.closed)
        self.assertFalse(session.committed)

    async def test_prepare_chat_missing_conversation_raises_404(self) -> None:
        project = make_project()
        session = FakeSession(
            [FakeResult(scalar=project), FakeResult(scalar=None)]
        )
        service = make_service(FakeSessionFactory([session]))

        with self.assertRaises(ConversationNotFoundError):
            await service.prepare_chat(
                "proj", "hi", conversation_id=uuid.uuid4()
            )

        self.assertFalse(session.committed)

    async def test_prepare_chat_embedding_failure_marks_attempt_failed_503(self) -> None:
        project = make_project()
        session1 = FakeSession(
            [FakeResult(scalar=project), FakeResult(scalar_one_value=0)]
        )
        attempt_holder = {}

        def get_attempt():
            return attempt_holder.get("attempt")

        session_mark = FakeSession(
            [FakeResult(dynamic_scalar=get_attempt)]
        )
        factory = FakeSessionFactory([session1, session_mark])

        class CapturingSession(FakeSession):
            pass

        embedding = FakeEmbeddingService(
            error=LLMProviderError(
                "rate limited",
                error_code="llm_rate_limited",
                retryable=True,
            )
        )
        service = make_service(factory, embedding=embedding)

        original_add = session1.add

        def capture_add(obj):
            if isinstance(obj, AnswerAttempt):
                attempt_holder["attempt"] = obj
            original_add(obj)

        session1.add = capture_add

        with self.assertRaises(ChatError) as ctx:
            await service.prepare_chat("proj", "hi")

        self.assertEqual(ctx.exception.status_code, 503)
        self.assertEqual(ctx.exception.error_code, "llm_rate_limited")
        self.assertTrue(ctx.exception.retryable)
        attempt = attempt_holder["attempt"]
        self.assertEqual(attempt.status, AttemptStatus.FAILED.value)
        self.assertEqual(attempt.error_code, "llm_rate_limited")
        self.assertIsNotNone(attempt.finished_at)
        self.assertTrue(session_mark.committed)

    async def test_prepare_chat_sync_provider_config_error_marks_failed(self) -> None:
        project = make_project()
        resource = make_resource(project.id)
        chunk = make_chunk(resource.id)
        session1 = FakeSession(
            [FakeResult(scalar=project), FakeResult(scalar_one_value=0)]
        )
        session2 = FakeSession(
            [
                FakeResult(
                    scalar=Conversation(
                        id=uuid.uuid4(), project_uuid=project.id
                    )
                ),
                FakeResult(scalars_list=[]),
                FakeResult(rows=[(chunk, resource, 0.1)]),
                FakeResult(rows=[]),
            ]
        )
        attempt_holder = {}

        def get_attempt():
            return attempt_holder.get("attempt")

        session_mark = FakeSession([FakeResult(dynamic_scalar=get_attempt)])
        factory = FakeSessionFactory([session1, session2, session_mark])
        original_add = session1.add

        def capture_add(obj):
            if isinstance(obj, AnswerAttempt):
                attempt_holder["attempt"] = obj
            original_add(obj)

        session1.add = capture_add
        from mini_rag.core.exceptions import LLMNotConfiguredError

        llm = FakeStreamLLM(
            sync_error=LLMNotConfiguredError("Generation model not set")
        )
        service = make_service(factory, llm=llm)

        with self.assertRaises(ChatError) as ctx:
            await service.prepare_chat("proj", "hi")

        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(ctx.exception.error_code, "llm_not_configured")
        attempt = attempt_holder["attempt"]
        self.assertEqual(attempt.status, AttemptStatus.FAILED.value)
        self.assertEqual(attempt.error_code, "llm_not_configured")


class PersistenceTests(unittest.IsolatedAsyncioTestCase):
    def make_attempt(self, plan: ChatStart) -> AnswerAttempt:
        return AnswerAttempt(
            id=plan.answer_attempt_uuid,
            conversation_uuid=plan.conversation_uuid,
            user_message_uuid=plan.user_message_uuid,
            status=AttemptStatus.RUNNING.value,
            citation_status=CitationStatus.PENDING.value,
        )

    async def test_persist_answered_answer_saves_message_citations_and_status(self) -> None:
        plan = make_plan(selected=make_selected_evidence(1))
        attempt = self.make_attempt(plan)
        session = FakeSession(
            [
                FakeResult(scalar_one_value=1),
                FakeResult(scalar=attempt),
            ]
        )
        service = make_service(FakeSessionFactory([session]))
        outcome = ChatOutcome(
            answer_text="Answer [S1]",
            status=AttemptStatus.ANSWERED,
            finish_reason="stop",
            input_tokens=10,
            output_tokens=4,
        )

        result = await service._persist_outcome(plan, outcome)

        self.assertTrue(result.persisted)
        self.assertEqual(result.assistant_message_id, plan.assistant_message_uuid)
        self.assertEqual(result.status, AttemptStatus.ANSWERED)
        self.assertEqual(result.citation_status, CitationStatus.VERIFIED)
        messages = [o for o in session.added if isinstance(o, Message)]
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0].id, plan.assistant_message_uuid)
        self.assertEqual(messages[0].position, 1)
        self.assertEqual(messages[0].role, MessageRole.ASSISTANT.value)
        self.assertEqual(messages[0].content, "Answer [S1]")
        self.assertEqual(messages[0].sources[0]["marker"], "S1")
        citations = [o for o in session.added if isinstance(o, AnswerCitation)]
        self.assertEqual(len(citations), 1)
        self.assertEqual(citations[0].marker, "S1")
        self.assertEqual(citations[0].chunk_text, "Evidence text 1")
        self.assertEqual(attempt.status, AttemptStatus.ANSWERED.value)
        self.assertIsNone(attempt.error_code)
        self.assertEqual(attempt.citation_status, CitationStatus.VERIFIED.value)
        self.assertEqual(attempt.assistant_message_uuid, plan.assistant_message_uuid)
        self.assertEqual(attempt.prompt_tokens, 10)
        self.assertEqual(attempt.completion_tokens, 4)
        self.assertIsNotNone(attempt.finished_at)
        self.assertTrue(session.committed)

    async def test_persist_answered_without_markers_marks_citation_failed(self) -> None:
        plan = make_plan(selected=make_selected_evidence(1))
        attempt = self.make_attempt(plan)
        session = FakeSession(
            [FakeResult(scalar_one_value=1), FakeResult(scalar=attempt)]
        )
        service = make_service(FakeSessionFactory([session]))

        result = await service._persist_outcome(
            plan,
            ChatOutcome(
                answer_text="Answer with no markers",
                status=AttemptStatus.ANSWERED,
                finish_reason="stop",
            ),
        )

        self.assertEqual(result.citation_status, CitationStatus.FAILED)
        self.assertEqual(attempt.citation_status, CitationStatus.FAILED.value)
        self.assertFalse(
            any(isinstance(o, AnswerCitation) for o in session.added)
        )

    async def test_persist_invalid_marker_keeps_valid_citation_row(self) -> None:
        plan = make_plan(selected=make_selected_evidence(1))
        attempt = self.make_attempt(plan)
        session = FakeSession(
            [FakeResult(scalar_one_value=1), FakeResult(scalar=attempt)]
        )
        service = make_service(FakeSessionFactory([session]))

        result = await service._persist_outcome(
            plan,
            ChatOutcome(
                answer_text="Answer [S1] and [S9]",
                status=AttemptStatus.ANSWERED,
                finish_reason="stop",
            ),
        )

        self.assertEqual(result.citation_status, CitationStatus.FAILED)
        citations = [o for o in session.added if isinstance(o, AnswerCitation)]
        self.assertEqual([c.marker for c in citations], ["S1"])

    async def test_persist_failed_without_text_skips_message_and_citations(self) -> None:
        plan = make_plan(selected=make_selected_evidence(1))
        attempt = self.make_attempt(plan)
        session = FakeSession([FakeResult(scalar=attempt)])
        service = make_service(FakeSessionFactory([session]))
        outcome = ChatOutcome(
            answer_text="",
            status=AttemptStatus.FAILED,
            error_code="llm_empty_response",
        )

        result = await service._persist_outcome(plan, outcome)

        self.assertTrue(result.persisted)
        self.assertIsNone(result.assistant_message_id)
        self.assertEqual(result.status, AttemptStatus.FAILED)
        self.assertEqual(attempt.status, AttemptStatus.FAILED.value)
        self.assertEqual(attempt.error_code, "llm_empty_response")
        self.assertIsNone(attempt.assistant_message_uuid)
        self.assertEqual(attempt.citation_status, CitationStatus.PENDING.value)
        messages = [o for o in session.added if isinstance(o, Message)]
        self.assertEqual(messages, [])

    async def test_persist_incomplete_partial_text_saves_message_without_citations(self) -> None:
        plan = make_plan(selected=make_selected_evidence(1))
        attempt = self.make_attempt(plan)
        session = FakeSession(
            [FakeResult(scalar_one_value=1), FakeResult(scalar=attempt)]
        )
        service = make_service(FakeSessionFactory([session]))
        outcome = ChatOutcome(
            answer_text="Partial [S1]",
            status=AttemptStatus.INCOMPLETE,
            error_code="llm_upstream_error",
        )

        result = await service._persist_outcome(plan, outcome)

        self.assertTrue(result.persisted)
        self.assertEqual(result.assistant_message_id, plan.assistant_message_uuid)
        self.assertEqual(result.status, AttemptStatus.INCOMPLETE)
        self.assertIsNone(result.citation_status)
        messages = [o for o in session.added if isinstance(o, Message)]
        self.assertEqual(messages[0].content, "Partial [S1]")
        citations = [o for o in session.added if isinstance(o, AnswerCitation)]
        self.assertEqual(citations, [])
        self.assertEqual(attempt.status, AttemptStatus.INCOMPLETE.value)
        self.assertEqual(attempt.error_code, "llm_upstream_error")
        self.assertEqual(attempt.citation_status, CitationStatus.PENDING.value)

    async def test_persist_retries_position_conflict(self) -> None:
        plan = make_plan(selected=make_selected_evidence(1))
        attempt = self.make_attempt(plan)
        conflict = IntegrityError(
            "INSERT", {}, Exception("uq_messages_conversation_position")
        )
        session1 = FakeSession(
            [FakeResult(scalar_one_value=1)], flush_errors=[conflict]
        )
        session2 = FakeSession(
            [FakeResult(scalar_one_value=2), FakeResult(scalar=attempt)]
        )
        factory = FakeSessionFactory([session1, session2])
        service = make_service(factory)

        result = await service._persist_outcome(
            plan,
            ChatOutcome(
                answer_text="Answer [S1]",
                status=AttemptStatus.ANSWERED,
                finish_reason="stop",
            ),
        )

        self.assertTrue(result.persisted)
        self.assertEqual(result.assistant_message_id, plan.assistant_message_uuid)
        self.assertEqual(len(factory.created), 2)
        self.assertTrue(session1.rolled_back)
        self.assertFalse(session1.committed)
        self.assertTrue(session2.committed)
        messages = [o for o in session2.added if isinstance(o, Message)]
        self.assertEqual(messages[0].position, 2)
        self.assertEqual(attempt.assistant_message_uuid, plan.assistant_message_uuid)

    async def test_persist_message_id_conflict_marks_failed_without_retry(self) -> None:
        plan = make_plan(selected=make_selected_evidence(1))
        attempt = self.make_attempt(plan)
        conflict = IntegrityError("INSERT", {}, Exception("messages_pkey"))
        session1 = FakeSession(
            [FakeResult(scalar_one_value=1)], flush_errors=[conflict]
        )
        session_mark = FakeSession([FakeResult(scalar=attempt)])
        factory = FakeSessionFactory([session1, session_mark])
        service = make_service(factory)

        result = await service._persist_outcome(
            plan,
            ChatOutcome(
                answer_text="Answer [S1]",
                status=AttemptStatus.ANSWERED,
                finish_reason="stop",
            ),
        )

        self.assertFalse(result.persisted)
        self.assertEqual(result.status, AttemptStatus.FAILED)
        self.assertEqual(result.error_code, "chat_persist_failed")
        self.assertEqual(len(factory.created), 2)
        self.assertEqual(attempt.status, AttemptStatus.FAILED.value)
        self.assertEqual(attempt.error_code, "chat_persist_failed")

    async def test_persistence_timeout_returns_none_and_keeps_task_running(self) -> None:
        plan = make_plan()
        service = make_service(FakeSessionFactory([]))
        release = asyncio.Event()

        async def slow_persist():
            await release.wait()
            return PersistResult(
                assistant_message_id=plan.assistant_message_uuid,
                status=AttemptStatus.ANSWERED,
                citation_status=CitationStatus.VERIFIED,
            )

        task = asyncio.create_task(slow_persist())
        with patch("mini_rag.services.chat_service.PERSIST_TIMEOUT_SECONDS", 0.01):
            result, was_cancelled = await service._await_task_bounded(task)

        self.assertIsNone(result)
        self.assertFalse(was_cancelled)
        self.assertFalse(task.done())
        release.set()
        self.assertEqual((await task).status, AttemptStatus.ANSWERED)


class RecordingChatService(ChatService):
    def __init__(self, **kwargs):
        super().__init__(
            session_factory=kwargs.get("session_factory", FakeSessionFactory([])),
            generation_llm=kwargs.get("generation_llm", FakeStreamLLM()),
            embedding_service=kwargs.get("embedding_service", FakeEmbeddingService()),
            compaction_service=kwargs.get("compaction_service", FakeCompactionService()),
            file_service=kwargs.get("file_service", FakeFileService()),
            settings=kwargs.get("settings", make_settings()),
        )
        self.outcomes = []

    async def _persist_outcome(self, plan, outcome):
        self.outcomes.append((plan, outcome))
        if not outcome.answer_text.strip():
            return PersistResult(
                assistant_message_id=None,
                status=outcome.status,
                citation_status=None,
                error_code=outcome.error_code,
                persisted=True,
            )
        return PersistResult(
            assistant_message_id=plan.assistant_message_uuid,
            status=outcome.status,
            citation_status=(
                CitationStatus.VERIFIED
                if outcome.status == AttemptStatus.ANSWERED
                else None
            ),
            error_code=outcome.error_code,
            persisted=True,
        )


def make_chunk_stream(chunks):
    async def generator():
        for chunk in chunks:
            if isinstance(chunk, BaseException):
                raise chunk
            yield chunk

    return generator()


class StreamEventsTests(unittest.IsolatedAsyncioTestCase):
    async def collect(self, events):
        return [event async for event in events]

    async def test_refusal_streams_exact_text_and_persists_refused(self) -> None:
        plan = make_plan(selected=[], refusal=True, provider_stream=None)
        service = RecordingChatService()

        events = await self.collect(service.stream_events(plan))

        self.assertEqual(
            [e["event"] for e in events],
            ["start", "evidence", "token", "done"],
        )
        self.assertEqual(events[0]["data"]["conversation_id"], str(plan.conversation_uuid))
        self.assertEqual(events[0]["data"]["answer_attempt_id"], str(plan.answer_attempt_uuid))
        self.assertEqual(events[1]["data"], {"items": []})
        self.assertEqual(events[2]["data"], {"text": REFUSAL_TEXT})
        done = events[3]["data"]
        self.assertEqual(done["assistant_message_id"], str(plan.assistant_message_uuid))
        self.assertEqual(done["status"], "refused")
        self.assertIsNone(done["finish_reason"])
        self.assertIsNone(done["citation_status"])
        _, outcome = service.outcomes[0]
        self.assertEqual(outcome.status, AttemptStatus.REFUSED)
        self.assertEqual(outcome.answer_text, REFUSAL_TEXT)

    async def test_answered_stream_emits_evidence_tokens_usage_and_done(self) -> None:
        selected = make_selected_evidence(1)
        chunks = [
            GenerationStreamChunk(text="Hello "),
            GenerationStreamChunk(
                text="world [S1]",
                finish_reason="stop",
                input_tokens=10,
                output_tokens=2,
            ),
        ]
        plan = make_plan(
            selected=selected,
            provider_stream=make_chunk_stream(chunks),
        )
        service = RecordingChatService()

        events = await self.collect(service.stream_events(plan))

        self.assertEqual(
            [e["event"] for e in events],
            ["start", "evidence", "token", "token", "done"],
        )
        self.assertEqual(events[1]["data"]["items"][0]["marker"], "S1")
        self.assertEqual(events[1]["data"]["items"][0]["locator"], "page 1")
        self.assertEqual(
            [e["data"]["text"] for e in events if e["event"] == "token"],
            ["Hello ", "world [S1]"],
        )
        done = events[-1]["data"]
        self.assertEqual(done["status"], "answered")
        self.assertEqual(done["finish_reason"], "stop")
        self.assertEqual(done["citation_status"], "verified")
        self.assertEqual(done["assistant_message_id"], str(plan.assistant_message_uuid))
        self.assertEqual(done["answer_attempt_id"], str(plan.answer_attempt_uuid))
        _, outcome = service.outcomes[0]
        self.assertEqual(outcome.status, AttemptStatus.ANSWERED)
        self.assertEqual(outcome.answer_text, "Hello world [S1]")
        self.assertEqual(outcome.input_tokens, 10)
        self.assertEqual(outcome.output_tokens, 2)

    async def test_provider_error_after_partial_text_emits_error_and_incomplete(self) -> None:
        chunks = [
            GenerationStreamChunk(text="Partial"),
            LLMProviderError(
                "upstream down",
                error_code="llm_upstream_error",
                retryable=True,
            ),
        ]
        plan = make_plan(provider_stream=make_chunk_stream(chunks))
        service = RecordingChatService()

        events = await self.collect(service.stream_events(plan))

        self.assertEqual(
            [e["event"] for e in events],
            ["start", "evidence", "token", "error", "done"],
        )
        self.assertEqual(
            events[3]["data"],
            {"code": "llm_upstream_error", "retryable": True},
        )
        done = events[4]["data"]
        self.assertEqual(done["status"], "incomplete")
        self.assertEqual(done["assistant_message_id"], str(plan.assistant_message_uuid))
        self.assertIsNone(done["citation_status"])
        _, outcome = service.outcomes[0]
        self.assertEqual(outcome.status, AttemptStatus.INCOMPLETE)
        self.assertEqual(outcome.error_code, "llm_upstream_error")
        self.assertEqual(outcome.answer_text, "Partial")

    async def test_provider_error_before_text_emits_error_and_failed(self) -> None:
        chunks = [
            LLMProviderError(
                "auth",
                error_code="llm_auth_failed",
                retryable=False,
            )
        ]
        plan = make_plan(provider_stream=make_chunk_stream(chunks))
        service = RecordingChatService()

        events = await self.collect(service.stream_events(plan))

        self.assertEqual(
            [e["event"] for e in events],
            ["start", "evidence", "error", "done"],
        )
        self.assertEqual(
            events[2]["data"],
            {"code": "llm_auth_failed", "retryable": False},
        )
        done = events[3]["data"]
        self.assertEqual(done["status"], "failed")
        self.assertIsNone(done["assistant_message_id"])
        _, outcome = service.outcomes[0]
        self.assertEqual(outcome.status, AttemptStatus.FAILED)
        self.assertEqual(outcome.error_code, "llm_auth_failed")

    async def test_empty_answer_emits_empty_response_error_and_failed(self) -> None:
        chunks = [GenerationStreamChunk(text="", finish_reason="stop")]
        plan = make_plan(provider_stream=make_chunk_stream(chunks))
        service = RecordingChatService()

        events = await self.collect(service.stream_events(plan))

        self.assertEqual(
            events[-2]["data"],
            {"code": "llm_empty_response", "retryable": False},
        )
        self.assertEqual(events[-1]["data"]["status"], "failed")
        _, outcome = service.outcomes[0]
        self.assertEqual(outcome.error_code, "llm_empty_response")

    async def test_missing_finish_reason_emits_incomplete_stream_error(self) -> None:
        chunks = [GenerationStreamChunk(text="partial text")]
        plan = make_plan(provider_stream=make_chunk_stream(chunks))
        service = RecordingChatService()

        events = await self.collect(service.stream_events(plan))

        self.assertEqual(
            events[-2]["data"],
            {"code": "llm_incomplete_stream", "retryable": True},
        )
        self.assertEqual(events[-1]["data"]["status"], "incomplete")
        _, outcome = service.outcomes[0]
        self.assertEqual(outcome.error_code, "llm_incomplete_stream")

    async def test_content_filter_finish_reason_emits_content_filtered_error(self) -> None:
        chunks = [
            GenerationStreamChunk(text="blocked"),
            GenerationStreamChunk(text="", finish_reason="content_filter"),
        ]
        plan = make_plan(provider_stream=make_chunk_stream(chunks))
        service = RecordingChatService()

        events = await self.collect(service.stream_events(plan))

        self.assertEqual(
            events[-2]["data"],
            {"code": "llm_content_filtered", "retryable": False},
        )
        self.assertEqual(events[-1]["data"]["status"], "incomplete")

    async def test_client_disconnect_persists_partial_as_incomplete(self) -> None:
        chunks = [
            GenerationStreamChunk(text="Partial "),
            GenerationStreamChunk(text="more", finish_reason="stop"),
        ]
        plan = make_plan(provider_stream=make_chunk_stream(chunks))
        service = RecordingChatService()

        events = service.stream_events(plan)
        first = await anext(events)
        second = await anext(events)
        token = await anext(events)
        self.assertEqual(first["event"], "start")
        self.assertEqual(second["event"], "evidence")
        self.assertEqual(token["data"]["text"], "Partial ")

        await events.aclose()

        self.assertEqual(len(service.outcomes), 1)
        _, outcome = service.outcomes[0]
        self.assertEqual(outcome.status, AttemptStatus.INCOMPLETE)
        self.assertEqual(outcome.error_code, "client_disconnected")
        self.assertEqual(outcome.answer_text, "Partial ")

    async def test_cancellation_during_provider_wait_persists_failed_disconnected(self) -> None:
        stall = asyncio.Event()

        class StallingLLM(FakeStreamLLM):
            def generate_text_stream(self, *args, **kwargs):
                stream = super().generate_text_stream(*args, **kwargs)
                self.stream = stream
                return stream

        class StallingStream:
            def __init__(self):
                self.started = asyncio.Event()

            def __aiter__(self):
                return self

            async def __anext__(self):
                self.started.set()
                await asyncio.Event().wait()

            async def aclose(self):
                return None

        stream = StallingStream()
        plan = make_plan(provider_stream=stream)
        service = RecordingChatService()

        async def consume():
            return [event async for event in service.stream_events(plan)]

        task = asyncio.create_task(consume())
        await stream.started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(len(service.outcomes), 1)
        _, outcome = service.outcomes[0]
        self.assertEqual(outcome.status, AttemptStatus.FAILED)
        self.assertEqual(outcome.error_code, "client_disconnected")
        self.assertEqual(outcome.answer_text, "")

    async def test_cancellation_during_persistence_keeps_terminal_outcome(self) -> None:
        release = asyncio.Event()
        entered = asyncio.Event()

        class DelayedService(RecordingChatService):
            async def _persist_outcome(self, plan, outcome):
                entered.set()
                await release.wait()
                return await super()._persist_outcome(plan, outcome)

        chunks = [GenerationStreamChunk(text="Done", finish_reason="stop")]
        plan = make_plan(provider_stream=make_chunk_stream(chunks))
        service = DelayedService()

        async def consume():
            return [event async for event in service.stream_events(plan)]

        task = asyncio.create_task(consume())
        await entered.wait()
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(len(service.outcomes), 1)
        _, outcome = service.outcomes[0]
        self.assertEqual(outcome.status, AttemptStatus.ANSWERED)
        self.assertEqual(outcome.answer_text, "Done")
        self.assertIsNone(outcome.error_code)


if __name__ == "__main__":
    unittest.main()
