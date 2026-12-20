import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import AnswerAttempt, AnswerAttemptEvidence, AnswerCitation


class AnswerAttemptRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def add(self, attempt: AnswerAttempt) -> AnswerAttempt:
        self.session.add(attempt)
        await self.session.flush()
        return attempt

    async def get_by_id(
        self, attempt_uuid: uuid.UUID
    ) -> AnswerAttempt | None:
        result = await self.session.execute(
            select(AnswerAttempt).where(AnswerAttempt.id == attempt_uuid)
        )
        return result.scalar_one_or_none()

    async def get_by_conversation(
        self, conversation_uuid: uuid.UUID
    ) -> list[AnswerAttempt]:
        result = await self.session.execute(
            select(AnswerAttempt)
            .where(AnswerAttempt.conversation_uuid == conversation_uuid)
            .order_by(AnswerAttempt.created_at, AnswerAttempt.id)
        )
        return list(result.scalars().all())


class AnswerEvidenceRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def add_many(
        self, evidence: list[AnswerAttemptEvidence]
    ) -> int:
        self.session.add_all(evidence)
        await self.session.flush()
        return len(evidence)

    async def get_by_attempt(
        self, attempt_uuid: uuid.UUID
    ) -> list[AnswerAttemptEvidence]:
        result = await self.session.execute(
            select(AnswerAttemptEvidence)
            .where(AnswerAttemptEvidence.attempt_uuid == attempt_uuid)
            .order_by(AnswerAttemptEvidence.final_rank)
        )
        return list(result.scalars().all())

    async def get_selected_by_attempt(
        self, attempt_uuid: uuid.UUID
    ) -> list[AnswerAttemptEvidence]:
        result = await self.session.execute(
            select(AnswerAttemptEvidence)
            .where(
                AnswerAttemptEvidence.attempt_uuid == attempt_uuid,
                AnswerAttemptEvidence.selected_for_prompt.is_(True),
            )
            .order_by(AnswerAttemptEvidence.final_rank)
        )
        return list(result.scalars().all())


class AnswerCitationRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def add_many(self, citations: list[AnswerCitation]) -> int:
        self.session.add_all(citations)
        await self.session.flush()
        return len(citations)

    async def get_by_attempt(
        self, attempt_uuid: uuid.UUID
    ) -> list[AnswerCitation]:
        result = await self.session.execute(
            select(AnswerCitation)
            .where(AnswerCitation.attempt_uuid == attempt_uuid)
            .order_by(AnswerCitation.citation_order)
        )
        return list(result.scalars().all())

    async def get_by_attempts(
        self, attempt_uuids: list[uuid.UUID]
    ) -> list[AnswerCitation]:
        if not attempt_uuids:
            return []
        result = await self.session.execute(
            select(AnswerCitation)
            .where(AnswerCitation.attempt_uuid.in_(attempt_uuids))
            .order_by(AnswerCitation.attempt_uuid, AnswerCitation.citation_order)
        )
        return list(result.scalars().all())
