import uuid
from dataclasses import dataclass

from sqlalchemy import delete, func, literal_column, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import Chunk, Resource


@dataclass(frozen=True)
class ChunkMatch:
    chunk: Chunk
    resource: Resource
    distance: float | None = None
    vector_rank: int | None = None
    keyword_rank: int | None = None
    rrf_score: float | None = None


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

    async def search_keyword_by_project(
        self,
        project_uuid: uuid.UUID,
        query: str,
        top_k: int = 5,
    ) -> list[ChunkMatch]:
        if not query or not query.strip() or top_k <= 0:
            return []
        search_config = literal_column("'english'")
        tsvector = func.to_tsvector(search_config, Chunk.chunk_text)
        tsquery = func.websearch_to_tsquery(search_config, query)
        rank = func.ts_rank_cd(tsvector, tsquery).label("rank")
        result = await self.session.execute(
            select(Chunk, Resource, rank)
            .join(Resource, Chunk.resource_uuid == Resource.id)
            .where(
                Resource.project_uuid == project_uuid,
                tsvector.op("@@")(tsquery),
            )
            .order_by(rank.desc(), Chunk.chunk_order, Chunk.id)
            .limit(top_k)
        )
        return [
            ChunkMatch(
                chunk=row[0],
                resource=row[1],
                distance=None,
            )
            for row in result.all()
        ]