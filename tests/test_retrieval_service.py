import unittest
import uuid

from mini_rag.core.exceptions import LLMProviderError
from mini_rag.services.retrieval_service import RetrievalService


class FakeEmbeddingService:
    def __init__(self, vectors):
        self.vectors = vectors
        self.calls = []

    async def embed_texts(self, texts):
        self.calls.append(list(texts))
        return self.vectors


class FakeChunkRepository:
    def __init__(self, matches=None):
        self.matches = list(matches or [])
        self.calls = []

    async def search_by_project(self, project_uuid, query_embedding, top_k):
        self.calls.append((project_uuid, query_embedding, top_k))
        return self.matches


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
