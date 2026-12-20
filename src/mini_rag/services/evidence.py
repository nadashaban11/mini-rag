import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from ..models import AnswerAttemptEvidence
from ..repositories import ChunkMatch


@dataclass(frozen=True)
class EvidenceCandidate:
    chunk_uuid: uuid.UUID
    source_id: uuid.UUID
    title: str
    text: str
    locator: str | None
    vector_rank: int | None
    final_rank: int
    keyword_rank: int | None = None
    rrf_score: float | None = None
    url: str | None = None


@dataclass(frozen=True)
class SelectedEvidence:
    marker: str
    chunk_uuid: uuid.UUID
    source_id: uuid.UUID
    title: str
    url: str | None
    locator: str | None
    text: str
    snippet: str
    vector_rank: int | None
    final_rank: int
    keyword_rank: int | None = None
    rrf_score: float | None = None


def format_locator(metadata: dict | None) -> str | None:
    if not isinstance(metadata, dict):
        return None
    page = metadata.get("page")
    if page is None:
        return None
    return f"page {page}"


def make_snippet(text: str, max_chars: int) -> str:
    single_line = " ".join(text.split())
    return single_line[:max_chars]


def build_candidates(matches: Sequence[ChunkMatch]) -> list[EvidenceCandidate]:
    candidates: list[EvidenceCandidate] = []
    seen_chunk_ids: set[uuid.UUID] = set()
    for match in matches:
        chunk = match.chunk
        resource = match.resource
        if chunk.id is None or chunk.id in seen_chunk_ids:
            continue
        seen_chunk_ids.add(chunk.id)
        vector_rank = match.vector_rank
        if vector_rank is None and match.keyword_rank is None:
            vector_rank = len(candidates) + 1
        candidates.append(
            EvidenceCandidate(
                chunk_uuid=chunk.id,
                source_id=resource.id,
                title=resource.original_filename or resource.stored_filename,
                text=chunk.chunk_text or "",
                locator=format_locator(chunk.chunk_metadata),
                vector_rank=vector_rank,
                final_rank=len(candidates) + 1,
                keyword_rank=match.keyword_rank,
                rrf_score=match.rrf_score,
            )
        )
    return candidates


def select_evidence(
    candidates: Sequence[EvidenceCandidate],
    max_items: int,
    max_chars: int,
    snippet_chars: int,
) -> list[SelectedEvidence]:
    selected: list[SelectedEvidence] = []
    used_chars = 0

    for candidate in candidates:
        if len(selected) >= max_items or used_chars >= max_chars:
            break
        if not candidate.text.strip():
            continue

        remaining = max_chars - used_chars
        text = candidate.text
        if len(text) > remaining:
            if selected:
                break
            text = text[:remaining]
            if not text.strip():
                break

        marker = f"S{len(selected) + 1}"
        selected.append(
            SelectedEvidence(
                marker=marker,
                chunk_uuid=candidate.chunk_uuid,
                source_id=candidate.source_id,
                title=candidate.title,
                url=candidate.url,
                locator=candidate.locator,
                text=text,
                snippet=make_snippet(text, snippet_chars),
                vector_rank=candidate.vector_rank,
                final_rank=candidate.final_rank,
                keyword_rank=candidate.keyword_rank,
                rrf_score=candidate.rrf_score,
            )
        )
        used_chars += len(text)
        if len(text) < len(candidate.text):
            break

    return selected


def build_evidence_rows(
    attempt_uuid: uuid.UUID,
    candidates: Sequence[EvidenceCandidate],
    selected: Sequence[SelectedEvidence],
) -> list[AnswerAttemptEvidence]:
    selected_chunk_ids = {item.chunk_uuid for item in selected}
    return [
        AnswerAttemptEvidence(
            attempt_uuid=attempt_uuid,
            target_type="chunk",
            chunk_uuid=candidate.chunk_uuid,
            vector_rank=candidate.vector_rank,
            keyword_rank=candidate.keyword_rank,
            rrf_score=candidate.rrf_score,
            final_rank=candidate.final_rank,
            selected_for_prompt=candidate.chunk_uuid in selected_chunk_ids,
        )
        for candidate in candidates
    ]


def evidence_payload(selected: Sequence[SelectedEvidence]) -> list[dict]:
    return [
        {
            "marker": item.marker,
            "chunk_id": str(item.chunk_uuid),
            "source_id": str(item.source_id),
            "title": item.title,
            "url": item.url,
            "snippet": item.snippet,
            "locator": item.locator,
        }
        for item in selected
    ]
