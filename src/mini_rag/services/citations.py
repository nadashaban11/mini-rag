import re
import uuid
from collections.abc import Sequence

from ..models import AnswerCitation, CitationStatus
from .evidence import SelectedEvidence

_MARKER_ITEM = r"S\s*\d+(?:\s*[-–—]\s*S?\s*\d+)?"
_MARKER_GROUP_RE = re.compile(
    rf"\[\s*({_MARKER_ITEM}(?:\s*(?:,|;|\band\b)\s*{_MARKER_ITEM})*)\s*\]",
    re.IGNORECASE,
)
_MARKER_ITEM_RE = re.compile(
    r"S\s*(\d+)(?:\s*[-–—]\s*S?\s*(\d+))?",
    re.IGNORECASE,
)


def extract_markers(text: str) -> list[int]:
    markers: list[int] = []
    seen: set[int] = set()
    for group in _MARKER_GROUP_RE.finditer(text or ""):
        for match in _MARKER_ITEM_RE.finditer(group.group(1)):
            start = int(match.group(1))
            end = int(match.group(2)) if match.group(2) else start
            if end < start:
                numbers = [start]
            else:
                numbers = range(start, end + 1)
            for number in numbers:
                if number not in seen:
                    seen.add(number)
                    markers.append(number)
    return markers


def classify_citations(
    markers: Sequence[int],
    evidence_count: int,
    mapped_markers: set[int] | None = None,
) -> CitationStatus:
    if not markers:
        return CitationStatus.FAILED
    for marker in markers:
        if marker < 1 or marker > evidence_count:
            return CitationStatus.FAILED
        if mapped_markers is not None and marker not in mapped_markers:
            return CitationStatus.FAILED
    return CitationStatus.VERIFIED


def build_citations(
    attempt_uuid: uuid.UUID,
    answer_text: str,
    selected: Sequence[SelectedEvidence],
    mapped_markers: set[int] | None = None,
) -> tuple[CitationStatus, list[AnswerCitation]]:
    markers = extract_markers(answer_text)
    status = classify_citations(markers, len(selected), mapped_markers)

    citations: list[AnswerCitation] = []
    for order, marker_number in enumerate(markers, start=1):
        if marker_number < 1 or marker_number > len(selected):
            continue
        if mapped_markers is not None and marker_number not in mapped_markers:
            continue
        item = selected[marker_number - 1]
        citations.append(
            AnswerCitation(
                attempt_uuid=attempt_uuid,
                chunk_uuid=item.chunk_uuid,
                marker=item.marker,
                citation_order=order,
                chunk_text=item.text,
                locator=item.locator,
                title=item.title,
                url=item.url,
            )
        )
    return status, citations
