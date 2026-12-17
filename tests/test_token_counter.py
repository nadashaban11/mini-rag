import unittest

from mini_rag.core.config import Settings
from mini_rag.services.compaction import MESSAGE_OVERHEAD_TOKENS, TokenCounter


class TokenCounterTests(unittest.TestCase):
    def test_empty_text_is_zero(self) -> None:
        counter = TokenCounter(chars_per_token=4)
        self.assertEqual(counter.count_text(""), 0)

    def test_estimates_ceil_by_chars_per_token(self) -> None:
        counter = TokenCounter(chars_per_token=4)
        self.assertEqual(counter.count_text("abcd"), 1)
        self.assertEqual(counter.count_text("abcde"), 2)

    def test_message_adds_overhead(self) -> None:
        counter = TokenCounter(chars_per_token=4)
        self.assertEqual(
            counter.count_message("abcd"), 1 + MESSAGE_OVERHEAD_TOKENS
        )

    def test_count_messages_sums(self) -> None:
        counter = TokenCounter(chars_per_token=4)
        self.assertEqual(
            counter.count_messages(["abcd", ""]),
            1 + MESSAGE_OVERHEAD_TOKENS + MESSAGE_OVERHEAD_TOKENS,
        )

    def test_invalid_ratio_raises(self) -> None:
        with self.assertRaises(ValueError):
            TokenCounter(chars_per_token=0)


class ChatBudgetSettingsTests(unittest.TestCase):
    def _settings(self, **overrides):
        values = dict(
            FILE_ALLOWED_TYPES=["application/pdf", "text/plain"],
            FILE_MAX_SIZE=10,
            FILE_DEFAULT_CHUNK_SIZE=524288,
            POSTGRES_USER="postgres",
            POSTGRES_PASSWORD="password",
            POSTGRES_DB="mini_rag",
            GENERATION_MODEL_ID="gpt-test",
            EMBEDDING_MODEL_ID="embed-test",
            EMBEDDING_SIZE=2048,
        )
        values.update(overrides)
        return Settings(_env_file=None, **values)

    def test_defaults_are_valid(self) -> None:
        settings = self._settings()
        self.assertEqual(settings.CHAT_COMPACTION_TRIGGER_MESSAGES, 100)
        self.assertEqual(settings.CHAT_COMPACTION_TRIGGER_TOKENS, 6000)
        self.assertEqual(settings.CHAT_COMPACTION_KEEP_MESSAGES, 12)
        self.assertEqual(settings.CHAT_COMPACTION_MAX_CHUNKS, 8)
        self.assertEqual(settings.CHAT_SUMMARY_MAX_TOKENS, 1000)

    def test_rejects_keep_messages_not_below_trigger(self) -> None:
        with self.assertRaises(ValueError):
            self._settings(
                CHAT_COMPACTION_TRIGGER_MESSAGES=10,
                CHAT_COMPACTION_KEEP_MESSAGES=10,
            )
