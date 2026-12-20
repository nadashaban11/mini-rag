import uuid

from ..core.error_codes import ChatErrorCode
from ..core.exceptions import LLMProviderError
from ..repositories import ChunkMatch, ChunkRepository
from .embedding_service import EmbeddingService

RETRIEVAL_VERSION = "hybrid-rrf-v1"


def fuse_rrf_matches(
    vector_matches: list[ChunkMatch],
    keyword_matches: list[ChunkMatch],
    limit: int,
    rrf_k: int,
) -> list[ChunkMatch]:
    if limit <= 0:
        return []

    entries: dict[object, dict] = {}
    seen_vector: set[object] = set()
    for rank, match in enumerate(vector_matches, start=1):
        key = match.chunk.id if match.chunk.id is not None else id(match.chunk)
        if key in seen_vector:
            continue
        seen_vector.add(key)
        entries[key] = {
            "chunk": match.chunk,
            "resource": match.resource,
            "distance": match.distance,
            "vector_rank": rank,
            "keyword_rank": None,
            "rrf_score": 1.0 / (rrf_k + rank),
        }

    seen_keyword: set[object] = set()
    for rank, match in enumerate(keyword_matches, start=1):
        key = match.chunk.id if match.chunk.id is not None else id(match.chunk)
        if key in seen_keyword:
            continue
        seen_keyword.add(key)
        contribution = 1.0 / (rrf_k + rank)
        if key in entries:
            entries[key]["keyword_rank"] = rank
            entries[key]["rrf_score"] += contribution
        else:
            entries[key] = {
                "chunk": match.chunk,
                "resource": match.resource,
                "distance": None,
                "vector_rank": None,
                "keyword_rank": rank,
                "rrf_score": contribution,
            }

    ordered = sorted(
        entries.values(),
        key=lambda entry: (
            -entry["rrf_score"],
            min(
                rank
                for rank in (entry["vector_rank"], entry["keyword_rank"])
                if rank is not None
            ),
            entry["vector_rank"] or 10**9,
            entry["keyword_rank"] or 10**9,
            str(entry["chunk"].id),
        ),
    )
    return [
        ChunkMatch(
            chunk=entry["chunk"],
            resource=entry["resource"],
            distance=entry["distance"],
            vector_rank=entry["vector_rank"],
            keyword_rank=entry["keyword_rank"],
            rrf_score=entry["rrf_score"],
        )
        for entry in ordered[:limit]
    ]


class RetrievalService:
    def __init__(
        self,
        chunk_repo: ChunkRepository,
        embedding_service: EmbeddingService,
        min_similarity: float = 0.25,
        rrf_k: int = 60,
    ):
        self.chunk_repo = chunk_repo
        self.embedding_service = embedding_service
        self.min_similarity = min_similarity
        self.rrf_k = rrf_k

    async def embed_query(self, query: str) -> list[float]:
        embeddings = await self.embedding_service.embed_texts([query])
        if len(embeddings) != 1:
            raise LLMProviderError(
                f"Embedding provider returned {len(embeddings)} vectors for one query",
                error_code=ChatErrorCode.LLM_INVALID_RESPONSE.value,
                retryable=False,
            )
        return embeddings[0]

    async def search_by_embedding(
        self,
        project_uuid: uuid.UUID,
        query_embedding: list[float],
        limit: int,
    ) -> list[ChunkMatch]:
        return await self.chunk_repo.search_by_project(
            project_uuid, query_embedding, limit
        )

    async def search(
        self,
        project_uuid: uuid.UUID,
        query: str,
        limit: int,
    ) -> list[ChunkMatch]:
        embedding = await self.embed_query(query)
        return await self.search_by_embedding(project_uuid, embedding, limit)

    async def search_hybrid_by_embedding(
        self,
        project_uuid: uuid.UUID,
        query: str,
        query_embedding: list[float],
        limit: int,
    ) -> list[ChunkMatch]:
        if limit <= 0:
            return []
        vector_matches = await self.chunk_repo.search_by_project(
            project_uuid, query_embedding, limit
        )
        vector_matches = [
            match
            for match in vector_matches
            if match.distance is not None
            and 1.0 - match.distance >= self.min_similarity
        ]
        keyword_matches = await self.chunk_repo.search_keyword_by_project(
            project_uuid, query, limit
        )
        return fuse_rrf_matches(
            vector_matches,
            keyword_matches,
            limit=limit,
            rrf_k=self.rrf_k,
        )

    async def search_hybrid(
        self,
        project_uuid: uuid.UUID,
        query: str,
        limit: int,
    ) -> list[ChunkMatch]:
        if limit <= 0:
            return []
        embedding = await self.embed_query(query)
        return await self.search_hybrid_by_embedding(
            project_uuid, query, embedding, limit
        )
