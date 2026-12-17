import unittest
import uuid

from mini_rag.models import CitationStatus
from mini_rag.services.citations import (
    build_citations,
    classify_citations,
    extract_markers,
)
from mini_rag.services.evidence import SelectedEvidence


def make_selected(marker: str, text: str) -> SelectedEvidence:
    return SelectedEvidence(
        marker=marker,
        chunk_uuid=uuid.uuid4(),
        source_id=uuid.uuid4(),
        title=f"doc-{marker}.pdf",
        url=None,
        locator="page 1",
        text=text,
        snippet=text,
        vector_rank=int(marker[1:]),
        final_rank=int(marker[1:]),
    )


class ExtractMarkersTests(unittest.TestCase):
    def test_extracts_in_first_appearance_order_and_dedupes(self) -> None:
        self.assertEqual(
            extract_markers("First [S2], later [S1] and again [S2]."),
            [2, 1],
        )

    def test_supports_list_forms(self) -> None:
        self.assertEqual(extract_markers("A [S1, S2] B [S3; S4]"), [1, 2, 3, 4])
        self.assertEqual(extract_markers("A [S1 and S2]"), [1, 2])

    def test_supports_ranges_and_whitespace_case(self) -> None:
        self.assertEqual(extract_markers("[S1-S3]"), [1, 2, 3])
        self.assertEqual(extract_markers("[s1]"), [1])
        self.assertEqual(extract_markers("[ S1 , S2 ]"), [1, 2])
        self.assertEqual(extract_markers("[S1 and S2-S4]"), [1, 2, 3, 4])

    def test_ignores_non_evidence_brackets(self) -> None:
        self.assertEqual(extract_markers("See [Figure 1] and [1]."), [])


class ClassifyCitationsTests(unittest.TestCase):
    def test_no_markers_fails(self) -> None:
        self.assertEqual(
            classify_citations([], 2), CitationStatus.FAILED
        )

    def test_in_range_markers_verified(self) -> None:
        self.assertEqual(
            classify_citations([1, 2], 2), CitationStatus.VERIFIED
        )

    def test_out_of_range_fails(self) -> None:
        self.assertEqual(
            classify_citations([1, 3], 2), CitationStatus.FAILED
        )

    def test_missing_evidence_mapping_fails(self) -> None:
        self.assertEqual(
            classify_citations([1, 2], 2, mapped_markers={1}),
            CitationStatus.FAILED,
        )


class BuildCitationsTests(unittest.TestCase):
    def test_builds_rows_in_first_appearance_order_with_snapshots(self) -> None:
        attempt_uuid = uuid.uuid4()
        selected = [
            make_selected("S1", "first text"),
            make_selected("S2", "second text"),
        ]

        status, citations = build_citations(
            attempt_uuid, "A [S2] then B [S1] and [S2].", selected
        )

        self.assertEqual(status, CitationStatus.VERIFIED)
        self.assertEqual(
            [(c.marker, c.citation_order) for c in citations],
            [("S2", 1), ("S1", 2)],
        )
        self.assertEqual(citations[0].chunk_text, "second text")
        self.assertEqual(citations[0].title, "doc-S2.pdf")
        self.assertEqual(citations[0].locator, "page 1")
        self.assertEqual(citations[0].attempt_uuid, attempt_uuid)

    def test_failed_status_still_persists_valid_citations(self) -> None:
        attempt_uuid = uuid.uuid4()
        selected = [make_selected("S1", "first text")]

        status, citations = build_citations(
            attempt_uuid, "Supported [S1] but bad [S9].", selected
        )

        self.assertEqual(status, CitationStatus.FAILED)
        self.assertEqual([c.marker for c in citations], ["S1"])
        self.assertEqual([c.citation_order for c in citations], [1])

    def test_no_markers_fails_with_no_rows(self) -> None:
        status, citations = build_citations(
            uuid.uuid4(), "No citations here.", [make_selected("S1", "text")]
        )

        self.assertEqual(status, CitationStatus.FAILED)
        self.assertEqual(citations, [])
