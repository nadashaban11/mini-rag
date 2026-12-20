import unittest
import uuid

from mini_rag.core.exceptions import LLMProviderError
from mini_rag.models import Chunk, Resource
from mini_rag.repositories.chunk import ChunkMatch
from mini_rag.services.retrieval_service import (
    RetrievalService,
    fuse_rrf_matches,
)


class FakeEmbeddingService:
    def __init__(self, vectors):
        self.vectors = vectors
        self.calls = []

    async def embed_texts(self, texts):
        self.calls.append(list(texts))
        return self.vectors


class FakeChunkRepository:
    def __init__(self, matches=None, keyword_matches=None):
        self.matches = list(matches or [])
        self.keyword_matches = list(keyword_matches or [])
        self.calls = []
        self.keyword_calls = []

    async def search_by_project(self, project_uuid, query_embedding, top_k):
        self.calls.append((project_uuid, query_embedding, top_k))
        return self.matches

    async def search_keyword_by_project(self, project_uuid, query, top_k):
        self.keyword_calls.append((project_uuid, query, top_k))
        return self.keyword_matches


def make_match(
    *,
    chunk_id: uuid.UUID | None = None,
    distance: float | None = 0.1,
    vector_rank: int | None = None,
    keyword_rank: int | None = None,
    rrf_score: float | None = None,
) -> ChunkMatch:
    chunk = Chunk(
        id=chunk_id or uuid.uuid4(),
        chunk_text="text",
        chunk_order=0,
    )
    resource = Resource(
        id=uuid.uuid4(),
        project_uuid=uuid.uuid4(),
        stored_filename="stored.txt",
        original_filename="doc.txt",
        content_type="text/plain",
        size=4,
    )
    return ChunkMatch(
        chunk=chunk,
        resource=resource,
        distance=distance,
        vector_rank=vector_rank,
        keyword_rank=keyword_rank,
        rrf_score=rrf_score,
    )


class RetrievalServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_embeds_query_and_searches_project(self) -> None:
        project_uuid = uuid.uuid4()
        matches = [object()]
        embeddings = FakeEmbeddingService([[0.1, 0.2]])
        repo = FakeChunkRepository(matches)
        service = RetrievalService(repo, embeddings)

        result = await service.search(project_uuid, "what is this?", limit=50)

        self.assertEqual(result, matches)
        self.assertEqual(embeddings.calls, [["what is this?"]])
        self.assertEqual(repo.calls, [(project_uuid, [0.1, 0.2], 50)])

    async def test_wrong_embedding_count_raises(self) -> None:
        service = RetrievalService(
            FakeChunkRepository(),
            FakeEmbeddingService([[0.1], [0.2]]),
        )

        with self.assertRaises(LLMProviderError):
            await service.search(uuid.uuid4(), "query", limit=50)

    async def test_hybrid_search_filters_by_similarity_and_fuses_rrf(self) -> None:
        project_uuid = uuid.uuid4()
        vector_top = make_match(distance=0.1)
        filtered_out = make_match(distance=0.8)
        vector_only = make_match(distance=0.3)
        keyword_only = make_match(distance=None)
        embeddings = FakeEmbeddingService([[0.1, 0.2]])
        repo = FakeChunkRepository(
            matches=[vector_top, filtered_out, vector_only],
            keyword_matches=[keyword_only],
        )
        repo.keyword_matches = [keyword_only, vector_top]
        service = RetrievalService(
            repo,
            embeddings,
            min_similarity=0.25,
            rrf_k=60,
        )

        result = await service.search_hybrid(
            project_uuid, "policy", limit=3
        )

        self.assertEqual(embeddings.calls, [["policy"]])
        self.assertEqual(repo.calls, [(project_uuid, [0.1, 0.2], 3)])
        self.assertEqual(repo.keyword_calls, [(project_uuid, "policy", 3)])
        self.assertEqual(
            [match.chunk.id for match in result],
            [vector_top.chunk.id, keyword_only.chunk.id, vector_only.chunk.id],
        )
        self.assertEqual(result[0].vector_rank, 1)
        self.assertEqual(result[0].keyword_rank, 2)
        self.assertAlmostEqual(result[0].rrf_score, 1 / 61 + 1 / 62)
        self.assertEqual(result[1].vector_rank, None)
        self.assertEqual(result[1].keyword_rank, 1)
        self.assertAlmostEqual(result[1].rrf_score, 1 / 61)
        self.assertIsNone(result[1].distance)
        self.assertEqual(result[2].vector_rank, 2)
        self.assertEqual(result[2].keyword_rank, None)
        self.assertAlmostEqual(result[2].rrf_score, 1 / 62)

    async def test_hybrid_search_keeps_keyword_only_match_without_vector_matches(self) -> None:
        keyword_match = make_match(distance=None)
        repo = FakeChunkRepository(keyword_matches=[keyword_match])
        service = RetrievalService(
            repo,
            FakeEmbeddingService([[0.1, 0.2]]),
            min_similarity=0.9,
        )

        result = await service.search_hybrid(uuid.uuid4(), "policy", limit=5)

        self.assertEqual(result, [
            ChunkMatch(
                chunk=keyword_match.chunk,
                resource=keyword_match.resource,
                distance=None,
                vector_rank=None,
                keyword_rank=1,
                rrf_score=1 / 61,
            )
        ])

    async def test_hybrid_search_skips_retrievers_for_non_positive_limit(self) -> None:
        repo = FakeChunkRepository(matches=[make_match()])
        embeddings = FakeEmbeddingService([[0.1, 0.2]])
        service = RetrievalService(repo, embeddings)

        self.assertEqual(await service.search_hybrid(uuid.uuid4(), "policy", 0), [])
        self.assertEqual(embeddings.calls, [])
        self.assertEqual(repo.calls, [])
        self.assertEqual(repo.keyword_calls, [])

    def test_rrf_tie_break_is_deterministic_and_respects_limit(self) -> None:
        first = make_match(distance=0.1)
        second = make_match(distance=0.2)
        merged = fuse_rrf_matches(
            [first, second],
            [],
            limit=1,
            rrf_k=60,
        )
        tied = fuse_rrf_matches(
            [first],
            [second],
            limit=5,
            rrf_k=60,
        )

        self.assertEqual(merged[0].chunk.id, first.chunk.id)
        self.assertEqual(len(tied), 2)
        self.assertEqual(tied[0].chunk.id, first.chunk.id)
        self.assertAlmostEqual(tied[0].rrf_score, 1 / 61)
