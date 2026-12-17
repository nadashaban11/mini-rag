import uuid

from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import AnswerAttempt, AttemptStatus, Message, MessageRole


class MessagePositionConflict(Exception):
    def __init__(self, message: str = "Message position conflict"):
        super().__init__(message)


class MessageIdConflict(Exception):
    def __init__(self, message: str = "Message id conflict"):
        super().__init__(message)


def _constraint_name(exc: IntegrityError) -> str | None:
    orig = exc.orig
    for candidate in (
        getattr(orig, "constraint_name", None),
        getattr(getattr(orig, "__cause__", None), "constraint_name", None),
    ):
        if candidate:
            return candidate
    text = str(exc)
    for name in ("uq_messages_conversation_position", "messages_pkey"):
        if name in text:
            return name
    return None


class MessageRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def add_many(self, messages: list[Message]) -> int:
        try:
            self.session.add_all(messages)
            await self.session.flush()
        except IntegrityError as exc:
            rollback = getattr(self.session, "rollback", None)
            if rollback is not None:
                await rollback()
            constraint = _constraint_name(exc)
            if constraint == "uq_messages_conversation_position":
                raise MessagePositionConflict(
                    "Message position already exists for conversation"
                ) from exc
            if constraint == "messages_pkey":
                raise MessageIdConflict("Message id already exists") from exc
            raise
        return len(messages)

    async def get_next_position(self, conversation_uuid: uuid.UUID) -> int:
        result = await self.session.execute(
            select(func.coalesce(func.max(Message.position), -1) + 1).where(
                Message.conversation_uuid == conversation_uuid
            )
        )
        return int(result.scalar_one())

    async def get_by_conversation(
        self,
        conversation_uuid: uuid.UUID,
    ) -> list[Message]:
        result = await self.session.execute(
            select(Message)
            .where(Message.conversation_uuid == conversation_uuid)
            .order_by(Message.position)
        )
        return list(result.scalars().all())

    async def get_history_by_conversation(
        self,
        conversation_uuid: uuid.UUID,
    ) -> list[Message]:
        successful_attempt_exists = (
            select(AnswerAttempt.id)
            .where(
                AnswerAttempt.conversation_uuid == conversation_uuid,
                AnswerAttempt.status.in_(
                    (
                        AttemptStatus.ANSWERED.value,
                        AttemptStatus.REFUSED.value,
                    )
                ),
                or_(
                    AnswerAttempt.user_message_uuid == Message.id,
                    AnswerAttempt.assistant_message_uuid == Message.id,
                ),
            )
            .exists()
        )
        result = await self.session.execute(
            select(Message)
            .where(
                Message.conversation_uuid == conversation_uuid,
                Message.role.in_(
                    (MessageRole.USER.value, MessageRole.ASSISTANT.value)
                ),
                successful_attempt_exists,
            )
            .order_by(Message.position)
        )
        return list(result.scalars().all())
