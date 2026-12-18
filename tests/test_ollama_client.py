"""Tests for the Ollama client.

Tests that don't require a live Ollama connection use mocking.
Tests that require Ollama are skipped automatically when Ollama is unavailable.
"""
import json
import unittest
from unittest.mock import MagicMock, patch

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm.ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaTimeoutError,
    _extract_json,
    _strip_think_tags,
)


# ---------------------------------------------------------------------------
# JSON extraction (no network, fully deterministic)
# ---------------------------------------------------------------------------
class TestExtractJson(unittest.TestCase):

    def test_plain_json_object(self):
        raw = '{"status": "PASS", "issues": []}'
        result = _extract_json(raw)
        self.assertEqual(result["status"], "PASS")

    def test_json_inside_markdown_fence(self):
        raw = '```json\n{"status": "FAIL", "issues": ["missing field"]}\n```'
        result = _extract_json(raw)
        self.assertEqual(result["status"], "FAIL")

    def test_json_inside_plain_fence(self):
        raw = '```\n{"key": "value"}\n```'
        result = _extract_json(raw)
        self.assertEqual(result["key"], "value")

    def test_json_embedded_in_prose(self):
        raw = 'Here is the result: {"x": 42} as requested.'
        result = _extract_json(raw)
        self.assertEqual(result["x"], 42)

    def test_json_array(self):
        raw = '[1, 2, 3]'
        result = _extract_json(raw)
        self.assertEqual(result, [1, 2, 3])

    def test_invalid_raises_value_error(self):
        with self.assertRaises(ValueError):
            _extract_json("this is not json at all and has no braces")

    def test_nested_json(self):
        raw = '{"tasks": [{"id": "T1", "deps": []}]}'
        result = _extract_json(raw)
        self.assertEqual(result["tasks"][0]["id"], "T1")


# ---------------------------------------------------------------------------
# Qwen3 think-tag stripping (no network, fully deterministic)
# ---------------------------------------------------------------------------
class TestStripThinkTags(unittest.TestCase):

    def test_strips_think_block(self):
        raw = "<think>I am reasoning here...</think>\nActual answer."
        self.assertEqual(_strip_think_tags(raw), "Actual answer.")

    def test_strips_multiline_think_block(self):
        raw = "<think>\nLine 1\nLine 2\n</think>\n\nThe real content."
        self.assertEqual(_strip_think_tags(raw), "The real content.")

    def test_no_think_block_unchanged(self):
        raw = '{"status": "PASS"}'
        self.assertEqual(_strip_think_tags(raw), raw)

    def test_empty_string_unchanged(self):
        self.assertEqual(_strip_think_tags(""), "")

    def test_only_think_block_returns_empty(self):
        raw = "<think>just thinking, nothing else</think>"
        self.assertEqual(_strip_think_tags(raw), "")

    def test_case_insensitive(self):
        raw = "<THINK>reasoning</THINK>Result"
        self.assertEqual(_strip_think_tags(raw), "Result")

    def test_json_after_think_block(self):
        raw = '<think>planning...</think>\n{"status": "PASS", "issues": []}'
        result = _strip_think_tags(raw)
        self.assertIn('"status"', result)
        self.assertNotIn("<think>", result)


# ---------------------------------------------------------------------------
# OllamaClient (mocked — no real network)
# ---------------------------------------------------------------------------
class TestOllamaClientMocked(unittest.TestCase):

    def _make_client(self):
        return OllamaClient(base_url="http://localhost:11434", model="qwen3:8b")

    @patch("llm.ollama_client._get")
    def test_ping_success(self, mock_get):
        mock_get.return_value = {"models": []}
        client = self._make_client()
        self.assertTrue(client.ping())

    @patch("llm.ollama_client._get")
    def test_ping_failure(self, mock_get):
        mock_get.side_effect = OllamaConnectionError("unreachable")
        client = self._make_client()
        self.assertFalse(client.ping())

    @patch("llm.ollama_client._get")
    def test_check_model_found(self, mock_get):
        mock_get.return_value = {"models": [{"name": "qwen3:8b"}]}
        client = self._make_client()
        self.assertTrue(client.check_model())

    @patch("llm.ollama_client._get")
    def test_check_model_not_found(self, mock_get):
        mock_get.return_value = {"models": [{"name": "llama3:8b"}]}
        client = self._make_client()
        self.assertFalse(client.check_model())

    @patch("llm.ollama_client._post")
    def test_chat_returns_content(self, mock_post):
        mock_post.return_value = {"message": {"content": "Hello from Qwen"}}
        client = self._make_client()
        result = client.chat("You are helpful.", "Say hello.")
        self.assertEqual(result, "Hello from Qwen")

    @patch("llm.ollama_client._post")
    def test_chat_empty_response_raises(self, mock_post):
        mock_post.return_value = {"message": {"content": ""}}
        client = self._make_client()
        with self.assertRaises(RuntimeError):
            client.chat("sys", "user")

    @patch("llm.ollama_client._post")
    def test_chat_json_parses_clean_json(self, mock_post):
        payload = {"status": "PASS", "issues": []}
        mock_post.return_value = {"message": {"content": json.dumps(payload)}}
        client = self._make_client()
        result = client.chat_json("sys", "user")
        self.assertEqual(result["status"], "PASS")

    @patch("llm.ollama_client._post")
    def test_chat_json_strips_markdown_fences(self, mock_post):
        payload = {"key": "value"}
        mock_post.return_value = {
            "message": {"content": f"```json\n{json.dumps(payload)}\n```"}
        }
        client = self._make_client()
        result = client.chat_json("sys", "user")
        self.assertEqual(result["key"], "value")

    @patch("llm.ollama_client._post")
    def test_chat_json_repairs_bad_json(self, mock_post):
        """After bad JSON, client retries with repair prompt."""
        good_payload = {"fixed": True}
        # First call returns bad JSON, second call returns good JSON
        mock_post.side_effect = [
            {"message": {"content": "not valid json {{{}"}},
            {"message": {"content": json.dumps(good_payload)}},
        ]
        client = self._make_client()
        result = client.chat_json("sys", "user", repair_attempts=2)
        self.assertTrue(result["fixed"])

    @patch("llm.ollama_client._post")
    def test_chat_json_raises_after_all_repair_attempts_fail(self, mock_post):
        mock_post.return_value = {"message": {"content": "still not json"}}
        client = self._make_client()
        with self.assertRaises(ValueError):
            client.chat_json("sys", "user", repair_attempts=2)


# ---------------------------------------------------------------------------
# Live Ollama tests (skipped if not available)
# ---------------------------------------------------------------------------
class TestOllamaLive(unittest.TestCase):
    """Integration tests that run only when Ollama is actually available."""

    @classmethod
    def setUpClass(cls):
        cls.client = OllamaClient()
        cls.ollama_available = cls.client.ping()
        cls.model_available  = cls.client.check_model() if cls.ollama_available else False

    def _require_ollama(self):
        if not self.ollama_available:
            self.skipTest("Ollama not available at localhost:11434")

    def _require_model(self):
        self._require_ollama()
        if not self.model_available:
            self.skipTest(f"Model '{self.client.model}' not available in Ollama")

    def test_ping_live(self):
        self._require_ollama()
        self.assertTrue(self.client.ping())

    def test_model_available_live(self):
        self._require_model()
        self.assertTrue(self.client.check_model())

    def test_simple_chat_live(self):
        self._require_model()
        response = self.client.chat(
            "You are a helpful assistant. Respond in one sentence.",
            "What is 2 + 2? Answer with just the number.",
        )
        self.assertIsInstance(response, str)
        self.assertGreater(len(response), 0)
        self.assertIn("4", response)

    def test_chat_json_live(self):
        self._require_model()
        result = self.client.chat_json(
            "You are a JSON-only responder. Always respond with valid JSON.",
            'Respond with: {"status": "ok", "value": 42}',
        )
        self.assertIsInstance(result, dict)
        self.assertIn("status", result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
