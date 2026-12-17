import uuid

from ..core.error_codes import ChatErrorCode
from ..core.exceptions import LLMProviderError
from ..repositories import ChunkMatch, ChunkRepository
from .embedding_service import EmbeddingService

RETRIEVAL_VERSION = "vector-v1"


class RetrievalService:
    def __init__(
        self,
        chunk_repo: ChunkRepository,
        embedding_service: EmbeddingService,
    ):
        self.chunk_repo = chunk_repo
        self.embedding_service = embedding_service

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
