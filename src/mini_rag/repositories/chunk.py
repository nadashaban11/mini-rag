import uuid
from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import Chunk, Resource


@dataclass(frozen=True)
class ChunkMatch:
    chunk: Chunk
    resource: Resource
    distance: float


class ChunkRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def add(self, chunk: Chunk) -> Chunk:
        self.session.add(chunk)
        await self.session.flush()
        return chunk

    async def add_many(self, chunks: list[Chunk]) -> int:
        self.session.add_all(chunks)
        await self.session.flush()
        return len(chunks)

    async def get_by_project_id(self, chunk_id: str) -> Chunk | None:
        result = await self.session.execute(
            select(Chunk).where(Chunk.id == chunk_id)
        )
        return result.scalar_one_or_none()

    async def delete_by_resource(self, resource_uuid: uuid.UUID) -> int:
        result = await self.session.execute(
            delete(Chunk).where(Chunk.resource_uuid == resource_uuid)
        )
        return result.rowcount

    async def search_by_project(
        self,
        project_uuid: uuid.UUID,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[ChunkMatch]:
        distance = Chunk.chunk_embedding.cosine_distance(query_embedding).label(
            "distance"
        )
        result = await self.session.execute(
            select(Chunk, Resource, distance)
            .join(Resource, Chunk.resource_uuid == Resource.id)
            .where(
                Resource.project_uuid == project_uuid,
                Chunk.chunk_embedding.is_not(None),
            )
            .order_by(distance)
            .limit(top_k)
        )
        return [
            ChunkMatch(
                chunk=row[0],
                resource=row[1],
                distance=float(row[2]),
            )
            for row in result.all()
        ]