"""Tests for QAAgent result parsing and validation.

All tests are deterministic (no live LLM) — they use mocked responses
to verify JSON parsing, normalization, and failure_type extraction.
"""
import json
import unittest
from unittest.mock import MagicMock

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.qa_agent import QAAgent, _validate_qa_result


# ---------------------------------------------------------------------------
# QA result normalization tests (no network)
# ---------------------------------------------------------------------------
class TestValidateQAResult(unittest.TestCase):

    def test_pass_result_preserved(self):
        data = {"status": "PASS", "issues": [], "suggestions": ["Minor nit"], "failure_type": None}
        result = _validate_qa_result(data)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["issues"], [])

    def test_fail_result_preserved(self):
        data = {
            "status": "FAIL",
            "issues": ["Missing index on users table"],
            "suggestions": ["Add CREATE INDEX"],
            "failure_type": "generation_error",
        }
        result = _validate_qa_result(data)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(len(result["issues"]), 1)

    def test_status_lowercased_normalized(self):
        data = {"status": "pass"}
        result = _validate_qa_result(data)
        self.assertEqual(result["status"], "PASS")

    def test_missing_issues_defaults_to_empty_list(self):
        data = {"status": "PASS"}
        result = _validate_qa_result(data)
        self.assertIsInstance(result["issues"], list)
        self.assertEqual(result["issues"], [])

    def test_missing_suggestions_defaults_to_empty_list(self):
        data = {"status": "PASS"}
        result = _validate_qa_result(data)
        self.assertIsInstance(result["suggestions"], list)

    def test_missing_failure_type_defaults_to_none(self):
        data = {"status": "PASS"}
        result = _validate_qa_result(data)
        self.assertIsNone(result["failure_type"])

    def test_non_list_issues_converted_to_list(self):
        data = {"status": "FAIL", "issues": "single string issue"}
        result = _validate_qa_result(data)
        self.assertIsInstance(result["issues"], list)

    def test_ambiguous_status_defaults_to_fail(self):
        data = {"status": "UNKNOWN"}
        result = _validate_qa_result(data)
        self.assertEqual(result["status"], "FAIL")

    def test_dependency_mismatch_failure_type_preserved(self):
        data = {
            "status": "FAIL",
            "issues": ["Schema contradicts API spec"],
            "suggestions": [],
            "failure_type": "dependency_mismatch:T2",
        }
        result = _validate_qa_result(data)
        self.assertEqual(result["failure_type"], "dependency_mismatch:T2")


# ---------------------------------------------------------------------------
# QAAgent mocked tests
# ---------------------------------------------------------------------------
class TestQAAgentMocked(unittest.TestCase):

    def _make_qa(self, qa_result_dict):
        mock_llm = MagicMock()
        mock_llm.chat_json.return_value = qa_result_dict
        return QAAgent(llm=mock_llm)

    def test_validate_returns_pass(self):
        qa = self._make_qa({"status": "PASS", "issues": [], "suggestions": [], "failure_type": None})
        result = qa.validate(
            project_name="TestProject",
            requirement="Build X",
            task_id="T1",
            task_description="Design database",
            artifact="CREATE TABLE users (id SERIAL PRIMARY KEY, ...);",
        )
        self.assertEqual(result["status"], "PASS")

    def test_frontend_validation_uses_deterministic_file_checks(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp_dir:
            html_path = Path(temp_dir) / "index.html"
            css_path = Path(temp_dir) / "styles.css"
            js_path = Path(temp_dir) / "scripts.js"
            html_path.write_text(
                '<html><head><link rel="stylesheet" href="styles.css"></head>'
                '<body><script src="scripts.js"></script></body></html>',
                encoding="utf-8",
            )
            css_path.write_text("body { color: green; }", encoding="utf-8")
            js_path.write_text("document.title = 'Shop';", encoding="utf-8")

            mock_llm = MagicMock()
            mock_llm.chat_json.return_value = {
                "status": "FAIL",
                "issues": ["subjective concern"],
                "suggestions": [],
            }
            qa = QAAgent(llm=mock_llm)
            result = qa.validate(
                project_name="shop",
                requirement="Build a landing page",
                task_id="T3",
                task_description="Implement the frontend",
                artifact="",
                written_files=[str(html_path), str(css_path), str(js_path)],
                required_capabilities=["frontend", "html", "css", "javascript"],
            )

        self.assertEqual(result["status"], "PASS")
        mock_llm.chat_json.assert_not_called()

    def test_documentation_validation_does_not_depend_on_subjective_qa(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp_dir:
            markdown_path = Path(temp_dir) / "README.md"
            markdown_path.write_text("# Landing page\n\nRun the site locally.", encoding="utf-8")
            mock_llm = MagicMock()
            mock_llm.chat_json.return_value = {"status": "FAIL", "issues": ["subjective concern"]}
            qa = QAAgent(llm=mock_llm)

            result = qa.validate(
                project_name="shop",
                requirement="Build a landing page",
                task_id="T5",
                task_description="Document the landing page",
                artifact="",
                written_files=[str(markdown_path)],
                required_capabilities=["documentation"],
            )

        self.assertEqual(result["status"], "PASS")
        mock_llm.chat_json.assert_not_called()

    def test_business_plan_validation_checks_substance_without_subjective_qa(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "financial_projections.md"
            report_path.write_text(
                "# Financial Projections\n\n"
                "Projected revenue is based on room occupancy, average daily rates, "
                "food and beverage sales, and seasonal demand. Operating costs include "
                "staffing, utilities, maintenance, and marketing. Review assumptions "
                "quarterly and update forecasts against actual performance.",
                encoding="utf-8",
            )
            mock_llm = MagicMock()
            mock_llm.chat_json.return_value = {
                "status": "FAIL",
                "issues": ["subjective concern"],
                "suggestions": [],
            }
            qa = QAAgent(llm=mock_llm)
            result = qa.validate(
                project_name="hotel",
                requirement="Create a hotel business plan",
                task_id="T3",
                task_description="Prepare financial projections",
                artifact="",
                written_files=[str(report_path)],
                required_capabilities=["financials"],
            )

        self.assertEqual(result["status"], "PASS")
        mock_llm.chat_json.assert_not_called()

    def test_business_plan_rejects_empty_and_placeholder_markdown(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "strategy.md"
            report_path.write_text("# Strategy\n\nTODO", encoding="utf-8")
            qa = QAAgent(llm=MagicMock())

            result = qa.validate(
                project_name="hotel",
                requirement="Create a hotel business plan",
                task_id="T5",
                task_description="Develop a strategy",
                artifact="",
                written_files=[str(report_path)],
                required_capabilities=["strategy"],
            )

        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(any("placeholder" in issue for issue in result["issues"]))

    def test_validate_returns_fail_with_issues(self):
        qa = self._make_qa({
            "status": "FAIL",
            "issues": ["No primary key defined"],
            "suggestions": ["Add PRIMARY KEY constraint"],
            "failure_type": "generation_error",
        })
        result = qa.validate(
            project_name="TestProject",
            requirement="Build X",
            task_id="T2",
            task_description="Design schema",
            artifact="CREATE TABLE users (name TEXT);",
        )
        self.assertEqual(result["status"], "FAIL")
        self.assertIn("No primary key defined", result["issues"])
        self.assertEqual(result["failure_type"], "generation_error")

    def test_validate_handles_capability_mismatch(self):
        qa = self._make_qa({
            "status": "FAIL",
            "issues": ["Agent lacks database expertise"],
            "suggestions": ["Reassign to db specialist"],
            "failure_type": "capability_mismatch",
        })
        result = qa.validate(
            project_name="TestProject",
            requirement="Build X",
            task_id="T3",
            task_description="Design schema",
            artifact="I don't know much about databases.",
        )
        self.assertEqual(result["failure_type"], "capability_mismatch")

    def test_validate_passes_correct_task_id_in_prompt(self):
        mock_llm = MagicMock()
        mock_llm.chat_json.return_value = {"status": "PASS", "issues": [], "suggestions": [], "failure_type": None}
        qa = QAAgent(llm=mock_llm)
        qa.validate(
            project_name="P",
            requirement="R",
            task_id="T99",
            task_description="Special task",
            artifact="artifact content",
        )
        call_args = mock_llm.chat_json.call_args
        user_prompt = call_args[0][1]
        self.assertIn("T99", user_prompt)

    def test_validate_truncates_long_artifact(self):
        """Very long artifacts should be truncated to avoid context overflow."""
        mock_llm = MagicMock()
        mock_llm.chat_json.return_value = {"status": "PASS", "issues": [], "suggestions": [], "failure_type": None}
        qa = QAAgent(llm=mock_llm)
        long_artifact = "x" * 10000
        qa.validate("P", "R", "T1", "desc", long_artifact)
        call_args = mock_llm.chat_json.call_args
        user_prompt = call_args[0][1]
        # Prompt should not contain the full 10000 chars of artifact
        self.assertLess(len(user_prompt), 10000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
