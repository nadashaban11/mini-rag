import json
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from mini_rag.api.routes.chat import _format_sse, chat_stream
from mini_rag.schemas.chat import ChatRequest
from mini_rag.services.chat_service import ChatStart


class ChatRequestSchemaTests(unittest.TestCase):
    def test_strips_query_and_parses_conversation_id(self) -> None:
        conversation_id = uuid.uuid4()
        request = ChatRequest(
            query="  hello world  ",
            conversation_id=str(conversation_id),
        )

        self.assertEqual(request.query, "hello world")
        self.assertEqual(request.conversation_id, conversation_id)

    def test_rejects_blank_query(self) -> None:
        with self.assertRaises(ValidationError):
            ChatRequest(query="   ")

    def test_rejects_overlong_query(self) -> None:
        with self.assertRaises(ValidationError):
            ChatRequest(query="x" * 10001)

    def test_respects_configured_max_query_chars(self) -> None:
        with patch(
            "mini_rag.schemas.chat.get_settings",
            return_value=SimpleNamespace(CHAT_MAX_QUERY_CHARS=5),
        ):
            self.assertEqual(ChatRequest(query="  12345  ").query, "12345")
            with self.assertRaises(ValidationError):
                ChatRequest(query="123456")

    def test_rejects_extra_fields(self) -> None:
        with self.assertRaises(ValidationError):
            ChatRequest(query="hello", extra_field="nope")

    def test_rejects_non_string_query(self) -> None:
        with self.assertRaises(ValidationError):
            ChatRequest(query=123)


class FakeChatService:
    def __init__(self):
        self.prepared = []
        self.plan = None
        self.closed = False

    async def prepare_chat(self, project_id, query, conversation_id=None):
        self.prepared.append((project_id, query, conversation_id))
        self.plan = ChatStart(
            conversation_uuid=uuid.uuid4(),
            user_message_uuid=uuid.uuid4(),
            answer_attempt_uuid=uuid.uuid4(),
            assistant_message_uuid=uuid.uuid4(),
            query=query,
            selected_evidence=[],
            refusal=True,
            provider_stream=None,
        )
        return self.plan

    async def stream_events(self, plan):
        try:
            yield {
                "event": "start",
                "data": {
                    "conversation_id": str(plan.conversation_uuid),
                    "user_message_id": str(plan.user_message_uuid),
                    "answer_attempt_id": str(plan.answer_attempt_uuid),
                },
            }
            yield {"event": "token", "data": {"text": "hello"}}
            yield {
                "event": "done",
                "data": {
                    "assistant_message_id": None,
                    "answer_attempt_id": str(plan.answer_attempt_uuid),
                    "status": "refused",
                    "finish_reason": None,
                    "citation_status": None,
                },
            }
        finally:
            self.closed = True


class ChatRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_route_returns_sse_stream_and_headers(self) -> None:
        service = FakeChatService()
        request = ChatRequest(query="  hi  ")

        response = await chat_stream("proj", request, service)

        self.assertIsInstance(response, StreamingResponse)
        self.assertEqual(response.media_type, "text/event-stream")
        self.assertEqual(
            response.headers["x-answer-attempt-id"],
            str(service.plan.answer_attempt_uuid),
        )
        self.assertEqual(service.prepared[0][0], "proj")
        self.assertEqual(service.prepared[0][1], "hi")
        self.assertIsNone(service.prepared[0][2])
        self.assertEqual(response.headers["x-accel-buffering"], "no")
        self.assertEqual(response.headers["cache-control"], "no-cache")

        body = "".join([chunk async for chunk in response.body_iterator])
        self.assertIn("event: start\ndata: ", body)
        self.assertIn('event: token\ndata: {"text":"hello"}\n\n', body)
        self.assertIn('event: done\ndata: ', body)
        self.assertTrue(body.endswith("\n\n"))
        self.assertTrue(service.closed)

    async def test_streaming_response_closes_inner_generator_on_disconnect(self) -> None:
        service = FakeChatService()
        response = await chat_stream(
            "proj", ChatRequest(query="hi"), service
        )

        first_chunk = await anext(response.body_iterator)
        self.assertTrue(first_chunk.startswith("event: start\ndata: "))
        self.assertFalse(service.closed)

        await response.body_iterator.aclose()
        self.assertTrue(service.closed)

    def test_format_sse(self) -> None:
        formatted = _format_sse("token", {"text": "hi"})
        self.assertEqual(formatted, 'event: token\ndata: {"text":"hi"}\n\n')


if __name__ == "__main__":
    unittest.main()
