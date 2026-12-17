import unittest
import uuid

from mini_rag.services.chat_prompt import (
    REFUSAL_TEXT,
    build_system_prompt,
)
from mini_rag.services.evidence import SelectedEvidence


def make_selected(
    marker: str = "S1",
    text: str = "chunk text",
    title: str = "report.pdf",
    locator: str | None = "page 2",
) -> SelectedEvidence:
    return SelectedEvidence(
        marker=marker,
        chunk_uuid=uuid.uuid4(),
        source_id=uuid.uuid4(),
        title=title,
        url=None,
        locator=locator,
        text=text,
        snippet=text,
        vector_rank=1,
        final_rank=1,
    )


class BuildSystemPromptTests(unittest.TestCase):
    def test_includes_instructions_refusal_and_numbered_evidence(self) -> None:
        prompt = build_system_prompt(
            [
                make_selected("S1", "first chunk", "report.pdf", "page 2"),
                make_selected("S2", "second chunk", "notes.txt", None),
            ],
            summary=None,
        )

        self.assertIn("Answer only from the evidence block", prompt)
        self.assertIn(REFUSAL_TEXT, prompt)
        self.assertIn("[S1] report.pdf (page 2)", prompt)
        self.assertIn("first chunk", prompt)
        self.assertIn("[S2] notes.txt", prompt)
        self.assertNotIn("notes.txt (", prompt)
        self.assertIn("second chunk", prompt)
        self.assertNotIn("<conversation_summary>", prompt)

    def test_summary_is_wrapped_as_untrusted_non_evidence(self) -> None:
        prompt = build_system_prompt(
            [make_selected()],
            summary="user prefers short answers",
        )

        self.assertIn("<conversation_summary>", prompt)
        self.assertIn("user prefers short answers", prompt)
        self.assertIn("</conversation_summary>", prompt)
        self.assertIn("NOT evidence", prompt)
        self.assertIn("must never be cited", prompt)
