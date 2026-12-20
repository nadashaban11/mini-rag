import unittest
import uuid
from datetime import datetime, timezone

from mini_rag.api.routes.conversations import get_conversation, list_conversations
from mini_rag.schemas.history import (
    ConversationHistoryResponse,
    ConversationListResponse,
    ConversationSummaryResponse,
)


class FakeHistoryService:
    def __init__(self):
        self.list_calls = []
        self.detail_calls = []

    async def list_conversations(self, project_id, limit=20, offset=0):
        self.list_calls.append((project_id, limit, offset))
        return ConversationListResponse(
            project_id=project_id,
            limit=limit,
            offset=offset,
            conversations=[
                ConversationSummaryResponse(
                    conversation_id=uuid.uuid4(),
                    created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                    message_count=0,
                )
            ],
        )

    async def get_conversation(self, project_id, conversation_id):
        self.detail_calls.append((project_id, conversation_id))
        return ConversationHistoryResponse(
            conversation_id=conversation_id,
            project_id=project_id,
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            turns=[],
        )


class ConversationRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_list_route_forwards_pagination(self) -> None:
        service = FakeHistoryService()

        response = await list_conversations(
            "proj", limit=10, offset=5, history_service=service
        )

        self.assertEqual(service.list_calls, [("proj", 10, 5)])
        self.assertEqual(response.limit, 10)
        self.assertEqual(response.offset, 5)

    async def test_detail_route_forwards_ids(self) -> None:
        service = FakeHistoryService()
        conversation_id = uuid.uuid4()

        response = await get_conversation(
            "proj", conversation_id, history_service=service
        )

        self.assertEqual(service.detail_calls, [("proj", conversation_id)])
        self.assertEqual(response.conversation_id, conversation_id)
