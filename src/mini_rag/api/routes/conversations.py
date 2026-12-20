import uuid

from fastapi import APIRouter, Depends, Query

from mini_rag.api.dependencies import get_history_service
from mini_rag.schemas.history import (
    ConversationHistoryResponse,
    ConversationListResponse,
)
from mini_rag.services.history_service import ConversationHistoryService

router = APIRouter(
    prefix="/api/v1",
    tags=["conversations"],
)


@router.get("/{project_id}/conversations", response_model=ConversationListResponse)
async def list_conversations(
    project_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    history_service: ConversationHistoryService = Depends(get_history_service),
) -> ConversationListResponse:
    return await history_service.list_conversations(
        project_id, limit=limit, offset=offset
    )


@router.get(
    "/{project_id}/conversations/{conversation_id}",
    response_model=ConversationHistoryResponse,
)
async def get_conversation(
    project_id: str,
    conversation_id: uuid.UUID,
    history_service: ConversationHistoryService = Depends(get_history_service),
) -> ConversationHistoryResponse:
    return await history_service.get_conversation(project_id, conversation_id)
