import uuid

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import Conversation


class ConversationRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def add(self, conversation: Conversation) -> Conversation:
        self.session.add(conversation)
        await self.session.flush()
        return conversation

    async def get_by_id(self, conversation_uuid: uuid.UUID) -> Conversation | None:
        result = await self.session.execute(
            select(Conversation).where(Conversation.id == conversation_uuid)
        )
        return result.scalar_one_or_none()

    async def get_by_id_for_update(
        self, conversation_uuid: uuid.UUID
    ) -> Conversation | None:
        result = await self.session.execute(
            select(Conversation)
            .where(Conversation.id == conversation_uuid)
            .with_for_update()
        )
        return result.scalar_one_or_none()

    async def get_by_id_and_project(
        self,
        conversation_uuid: uuid.UUID,
        project_uuid: uuid.UUID,
    ) -> Conversation | None:
        result = await self.session.execute(
            select(Conversation).where(
                Conversation.id == conversation_uuid,
                Conversation.project_uuid == project_uuid,
            )
        )
        return result.scalar_one_or_none()

    async def delete(self, conversation_uuid: uuid.UUID) -> None:
        await self.session.execute(
            delete(Conversation).where(Conversation.id == conversation_uuid)
        )
