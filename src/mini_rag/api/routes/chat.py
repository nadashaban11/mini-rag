import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from mini_rag.api.dependencies import get_chat_service
from mini_rag.schemas.chat import ChatRequest
from mini_rag.services.chat_service import ChatService

router = APIRouter(
    prefix="/api/v1",
    tags=["chat"],
)


def _format_sse(event: str, data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


async def _sse_stream(events: AsyncIterator[dict]) -> AsyncIterator[str]:
    try:
        async for event in events:
            yield _format_sse(event["event"], event["data"])
    finally:
        aclose = getattr(events, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except BaseException:
                pass


@router.post("/{project_id}/chat/stream")
async def chat_stream(
    project_id: str,
    request: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
):
    plan = await chat_service.prepare_chat(
        project_id,
        request.query,
        request.conversation_id,
    )
    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "X-Answer-Attempt-Id": str(plan.answer_attempt_uuid),
    }
    return StreamingResponse(
        _sse_stream(chat_service.stream_events(plan)),
        media_type="text/event-stream",
        headers=headers,
    )
