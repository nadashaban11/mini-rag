import unittest
import uuid

from sqlalchemy.dialects import postgresql

from mini_rag.models import Chunk, Resource
from mini_rag.repositories.chunk import ChunkMatch, ChunkRepository


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class FakeSession:
    def __init__(self, rows=()):
        self.rows = list(rows)
        self.statements = []

    async def execute(self, statement):
        self.statements.append(statement)
        return FakeResult(self.rows)


class ChunkRepositorySearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_returns_matches_with_distance(self) -> None:
        chunk = Chunk(chunk_text="hello", chunk_order=0)
        resource = Resource(
            project_uuid=uuid.uuid4(),
            stored_filename="abc.txt",
            original_filename="hello.txt",
            content_type="text/plain",
            size=5,
        )
        session = FakeSession([(chunk, resource, 0.25)])
        repo = ChunkRepository(session)

        matches = await repo.search_by_project(
            uuid.uuid4(), [0.1, 0.2, 0.3], top_k=3
        )

        self.assertEqual(
            matches,
            [ChunkMatch(chunk=chunk, resource=resource, distance=0.25)],
        )

    async def test_query_is_scoped_to_project_and_ordered_by_distance(self) -> None:
        session = FakeSession()
        repo = ChunkRepository(session)

        await repo.search_by_project(uuid.uuid4(), [0.1, 0.2, 0.3], top_k=5)

        sql = str(
            session.statements[0].compile(dialect=postgresql.dialect())
        )
        self.assertIn("<=>", sql)
        self.assertIn("resources.project_uuid", sql)
        self.assertIn("ORDER BY", sql)
        self.assertIn("LIMIT", sql)

    async def test_keyword_search_uses_fts_scoped_to_project(self) -> None:
        chunk = Chunk(chunk_text="policy text", chunk_order=1)
        resource = Resource(
            project_uuid=uuid.uuid4(),
            stored_filename="policy.txt",
            original_filename="policy.txt",
            content_type="text/plain",
            size=11,
        )
        session = FakeSession([(chunk, resource, 0.5)])
        repo = ChunkRepository(session)

        matches = await repo.search_keyword_by_project(
            uuid.uuid4(), "policy text", top_k=4
        )

        self.assertEqual(
            matches,
            [ChunkMatch(chunk=chunk, resource=resource, distance=None)],
        )
        sql = str(
            session.statements[0].compile(dialect=postgresql.dialect())
        )
        self.assertIn("to_tsvector", sql)
        self.assertIn("websearch_to_tsquery", sql)
        self.assertIn("@@", sql)
        self.assertIn("ts_rank_cd", sql)
        self.assertIn("resources.project_uuid", sql)
        self.assertIn("ORDER BY", sql)
        self.assertIn("LIMIT", sql)
        self.assertIn("%(param_1)s", sql)

    async def test_keyword_search_skips_blank_query(self) -> None:
        session = FakeSession()
        repo = ChunkRepository(session)

        self.assertEqual(
            await repo.search_keyword_by_project(uuid.uuid4(), "   ", top_k=4),
            [],
        )
        self.assertEqual(session.statements, [])
