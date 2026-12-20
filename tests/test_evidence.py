import unittest
import uuid

from mini_rag.models import Chunk, Resource
from mini_rag.repositories.chunk import ChunkMatch
from mini_rag.services.evidence import (
    EvidenceCandidate,
    build_candidates,
    build_evidence_rows,
    evidence_payload,
    make_snippet,
    select_evidence,
)


def make_match(
    *,
    text: str = "chunk text",
    metadata: dict | None = None,
    chunk_id: uuid.UUID | None = None,
    resource_id: uuid.UUID | None = None,
    original_filename: str = "report.pdf",
    distance: float = 0.1,
) -> ChunkMatch:
    chunk_id = chunk_id or uuid.uuid4()
    resource_id = resource_id or uuid.uuid4()
    chunk = Chunk(
        id=chunk_id,
        chunk_text=text,
        chunk_order=0,
        chunk_metadata=metadata if metadata is not None else {"page": 2},
    )
    resource = Resource(
        id=resource_id,
        project_uuid=uuid.uuid4(),
        stored_filename="stored.pdf",
        original_filename=original_filename,
        content_type="application/pdf",
        size=len(text),
    )
    return ChunkMatch(chunk=chunk, resource=resource, distance=distance)


def make_candidate(
    index: int,
    text: str,
    *,
    source_id: uuid.UUID | None = None,
    title: str = "doc.pdf",
    locator: str | None = "page 1",
) -> EvidenceCandidate:
    return EvidenceCandidate(
        chunk_uuid=uuid.uuid4(),
        source_id=source_id or uuid.uuid4(),
        title=title,
        text=text,
        locator=locator,
        vector_rank=index,
        final_rank=index,
    )


class BuildCandidatesTests(unittest.TestCase):
    def test_maps_resource_and_chunk_fields_and_dedupes(self) -> None:
        match = make_match(text="hello world", metadata={"page": 7})
        duplicate = make_match(
            text="hello world",
            metadata={"page": 7},
            chunk_id=match.chunk.id,
            resource_id=match.resource.id,
            original_filename=match.resource.original_filename,
        )

        candidates = build_candidates([match, duplicate])

        self.assertEqual(len(candidates), 1)
        candidate = candidates[0]
        self.assertEqual(candidate.chunk_uuid, match.chunk.id)
        self.assertEqual(candidate.source_id, match.resource.id)
        self.assertEqual(candidate.title, "report.pdf")
        self.assertEqual(candidate.text, "hello world")
        self.assertEqual(candidate.locator, "page 7")
        self.assertEqual(candidate.vector_rank, 1)
        self.assertEqual(candidate.final_rank, 1)
        self.assertIsNone(candidate.keyword_rank)
        self.assertIsNone(candidate.rrf_score)

    def test_missing_page_gives_no_locator(self) -> None:
        candidates = build_candidates([make_match(metadata={})])
        self.assertIsNone(candidates[0].locator)

    def test_preserves_hybrid_rank_metadata(self) -> None:
        base = make_match(text="hybrid")
        match = ChunkMatch(
            chunk=base.chunk,
            resource=base.resource,
            distance=None,
            vector_rank=None,
            keyword_rank=2,
            rrf_score=1 / 62,
        )

        candidates = build_candidates([match])

        self.assertIsNone(candidates[0].vector_rank)
        self.assertEqual(candidates[0].keyword_rank, 2)
        self.assertAlmostEqual(candidates[0].rrf_score, 1 / 62)
        rows = build_evidence_rows(uuid.uuid4(), candidates, [])
        self.assertIsNone(rows[0].vector_rank)
        self.assertEqual(rows[0].keyword_rank, 2)
        self.assertAlmostEqual(rows[0].rrf_score, 1 / 62)


class SelectEvidenceTests(unittest.TestCase):
    def test_caps_number_of_items(self) -> None:
        candidates = [make_candidate(i, f"text {i}") for i in range(1, 5)]

        selected = select_evidence(
            candidates, max_items=2, max_chars=1000, snippet_chars=100
        )

        self.assertEqual([item.marker for item in selected], ["S1", "S2"])

    def test_caps_character_budget_and_stops(self) -> None:
        candidates = [
            make_candidate(1, "a" * 100),
            make_candidate(2, "b" * 100),
            make_candidate(3, "c" * 100),
        ]

        selected = select_evidence(
            candidates, max_items=8, max_chars=250, snippet_chars=100
        )

        self.assertEqual(len(selected), 2)
        self.assertEqual(sum(len(item.text) for item in selected), 200)

    def test_first_candidate_longer_than_budget_is_truncated(self) -> None:
        candidates = [
            make_candidate(1, "a" * 100),
            make_candidate(2, "b" * 10),
        ]

        selected = select_evidence(
            candidates, max_items=8, max_chars=50, snippet_chars=500
        )

        self.assertEqual(len(selected), 1)
        self.assertEqual(len(selected[0].text), 50)
        self.assertEqual(selected[0].marker, "S1")

    def test_empty_candidates_are_skipped(self) -> None:
        candidates = [
            make_candidate(1, ""),
            make_candidate(2, "   \n "),
            make_candidate(3, "hello"),
            make_candidate(4, "world"),
        ]

        selected = select_evidence(
            candidates, max_items=2, max_chars=1000, snippet_chars=100
        )

        self.assertEqual([item.text for item in selected], ["hello", "world"])
        self.assertEqual([item.marker for item in selected], ["S1", "S2"])

    def test_snippet_is_single_line_and_capped(self) -> None:
        self.assertEqual(
            make_snippet("line1\n\nline2   more", 500),
            "line1 line2 more",
        )
        self.assertEqual(make_snippet("abcdef", 4), "abcd")

    def test_payload_shape_for_sse(self) -> None:
        candidate = make_candidate(1, "hello", title="doc.pdf", locator="page 2")

        selected = select_evidence(
            [candidate], max_items=8, max_chars=1000, snippet_chars=500
        )
        payload = evidence_payload(selected)

        self.assertEqual(
            payload,
            [
                {
                    "marker": "S1",
                    "chunk_id": str(candidate.chunk_uuid),
                    "source_id": str(candidate.source_id),
                    "title": "doc.pdf",
                    "url": None,
                    "snippet": "hello",
                    "locator": "page 2",
                }
            ],
        )


class BuildEvidenceRowsTests(unittest.TestCase):
    def test_marks_only_selected_candidates(self) -> None:
        attempt_uuid = uuid.uuid4()
        candidates = [
            make_candidate(1, ""),
            make_candidate(2, "selected text"),
            make_candidate(3, "not selected"),
        ]
        selected = select_evidence(
            candidates, max_items=1, max_chars=1000, snippet_chars=100
        )

        rows = build_evidence_rows(attempt_uuid, candidates, selected)

        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row.attempt_uuid == attempt_uuid for row in rows))
        self.assertEqual(
            [row.selected_for_prompt for row in rows], [False, True, False]
        )
        self.assertEqual([row.final_rank for row in rows], [1, 2, 3])
