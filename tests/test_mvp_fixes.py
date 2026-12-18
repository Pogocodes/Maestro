import unittest
import os
import shutil
from pathlib import Path
from orchestration.artifact_manager import ArtifactManager
from maestro_core import Task, Status
from orchestration.registry import build_llm_profiles
from orchestration.llm_orchestrator import LLMOrchestrator
from agents.qa_agent import QAAgent
from unittest.mock import MagicMock

class TestArtifactManager(unittest.TestCase):
    def setUp(self):
        self.base_dir = "test_workspace"
        os.makedirs(self.base_dir, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.base_dir, ignore_errors=True)

    def test_create_project_directory(self):
        proj_path = ArtifactManager.create_project("test_proj", base_dir=self.base_dir)
        self.assertTrue(proj_path.exists())
        self.assertTrue(proj_path.is_dir())

    def test_parse_file_blocks(self):
        artifact = (
            "Here is the code:\n"
            "FILE: index.html\n"
            "```html\n"
            "<html><body>Hello</body></html>\n"
            "```\n"
            "FILE: styles.css\n"
            "```css\n"
            "body { margin: 0; }\n"
            "```\n"
        )
        blocks = ArtifactManager.parse_file_blocks(artifact)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0][0], "index.html")
        self.assertEqual(blocks[0][1], "<html><body>Hello</body></html>")
        self.assertEqual(blocks[1][0], "styles.css")
        self.assertEqual(blocks[1][1], "body { margin: 0; }")

    def test_write_html_css_js(self):
        artifact = "FILE: index.html\n```\n<html></html>\n```\n"
        paths = ArtifactManager.materialize(artifact, output_dir=os.path.join(self.base_dir, "test_proj2"))
        self.assertEqual(len(paths), 1)
        self.assertTrue(os.path.exists(paths[0]))
        with open(paths[0], "r") as f:
            self.assertEqual(f.read(), "<html></html>")

    def test_ensure_index_page_aliases_generated_html(self):
        project_dir = ArtifactManager.create_project("alias_test", base_dir=self.base_dir)
        source = ArtifactManager.save_artifact(
            "kiranaLandingPage.html",
            "<html><body>Shop</body></html>",
            project_dir,
        )

        paths = ArtifactManager.ensure_index_page([str(source)], str(project_dir))

        index_path = project_dir / "index.html"
        self.assertIn(str(index_path), paths)
        self.assertEqual(index_path.read_text(encoding="utf-8"), "<html><body>Shop</body></html>")

    def test_malformed_html_rejected_by_qa(self):
        proj_path = ArtifactManager.create_project("qa_test", base_dir=self.base_dir)
        index_path = ArtifactManager.save_artifact("index.html", "<html><body>No closing tags", proj_path)
        
        qa = QAAgent(llm=MagicMock())
        qa.llm.chat_json.return_value = {"status": "PASS", "issues": [], "suggestions": []}
        
        # Deterministic check should fail it before hitting the mock LLM
        res = qa.validate(
            project_name="qa_test",
            requirement="test",
            task_id="T1",
            task_description="test",
            artifact="",
            written_files=[str(index_path)]
        )
        self.assertEqual(res["status"], "FAIL")
        self.assertTrue(any("missing </html>" in i for i in res["issues"]))


class TestArtifactClassification(unittest.TestCase):
    def test_classify_website(self):
        # We need to import the function from main.py, but since it's a script, 
        # we can just redefine it or import if possible. Let's import.
        import sys
        import os
        sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
        from main import classify_artifact_type
        
        self.assertEqual(classify_artifact_type("build a landing page"), "WEBSITE")
        self.assertEqual(classify_artifact_type("HTML website"), "WEBSITE")

    def test_classify_document(self):
        from main import classify_artifact_type
        self.assertEqual(classify_artifact_type("create a business plan"), "DOCUMENT")
        self.assertEqual(classify_artifact_type("write documentation"), "DOCUMENT")

    def test_classify_code(self):
        from main import classify_artifact_type
        self.assertEqual(classify_artifact_type("build a python app"), "CODE")
        self.assertEqual(classify_artifact_type("write software"), "CODE")


class TestAgentMatchingAndRecovery(unittest.TestCase):
    def setUp(self):
        self.profiles = build_llm_profiles()
        self.planner = next(p for p in self.profiles if p.name == "planner")
        self.developer = next(p for p in self.profiles if p.name == "developer")
        self.qa = next(p for p in self.profiles if p.name == "qa")

    def test_capability_matching_frontend(self):
        from maestro_core import rank_agents
        task = Task(task_id="T1", description="Build frontend", required_capabilities=["frontend", "html"])
        ranked = rank_agents(self.profiles, task)
        # Filter 0 completeness as Orchestrator does
        ranked = [r for r in ranked if r[0][1][0] > 0]
        
        self.assertTrue(len(ranked) > 0)
        self.assertEqual(ranked[0][1].name, "developer")

    def test_capability_matching_qa(self):
        from maestro_core import rank_agents
        task = Task(task_id="T2", description="Test", required_capabilities=["testing"])
        ranked = rank_agents(self.profiles, task)
        ranked = [r for r in ranked if r[0][1][0] > 0]
        
        self.assertTrue(len(ranked) > 0)
        self.assertEqual(ranked[0][1].name, "qa")

    def test_capability_matching_business_plan_sections(self):
        from maestro_core import rank_agents

        for capability in ("market_analysis", "business_model", "financials", "operations", "strategy"):
            with self.subTest(capability=capability):
                task = Task(
                    task_id="T1",
                    description=f"Create {capability} section",
                    required_capabilities=[capability],
                )
                ranked = rank_agents(self.profiles, task)
                ranked = [item for item in ranked if item[0][1][0] > 0]

                self.assertTrue(ranked)
                self.assertEqual(ranked[0][1].name, "planner")

    def test_failed_developer_not_reassigned_to_incompatible_planner(self):
        from maestro_core import rank_agents
        task = Task(task_id="T3", description="Build frontend", required_capabilities=["frontend"])
        
        # Exclude developer (simulate reassignment)
        ranked = rank_agents(self.profiles, task, exclude=["developer"])
        ranked = [r for r in ranked if r[0][1][0] > 0]
        
        # Neither planner nor QA have 'frontend' capability (completeness > 0)
        # So ranked should be empty, preventing incompatible reassignment
        self.assertEqual(len(ranked), 0)

if __name__ == '__main__':
    unittest.main()
