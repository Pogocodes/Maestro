import tempfile
import unittest
from pathlib import Path

from orchestration.frontend_tester import run_frontend_smoke_tests


class TestFrontendSmokeTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.project_dir = Path(self.temp_dir.name)
        (self.project_dir / "index.html").write_text(
            '<!doctype html><html><head><link rel="stylesheet" href="styles.css">'
            '</head><body><nav><a href="#products">Products</a></nav>'
            '<main id="products"><img src="missing.jpg">'
            '<script src="scripts.js"></script></main></body></html>',
            encoding="utf-8",
        )
        (self.project_dir / "styles.css").write_text("body { color: #222; }", encoding="utf-8")
        (self.project_dir / "scripts.js").write_text("document.title = 'Shop';", encoding="utf-8")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_valid_page_passes_and_reports_missing_images_as_warning(self):
        report, passed = run_frontend_smoke_tests(self.project_dir)

        self.assertTrue(passed)
        self.assertIn("**Result:** PASS", report)
        self.assertIn("Image asset not found: missing.jpg", report)

    def test_missing_local_script_fails(self):
        (self.project_dir / "index.html").write_text(
            "<html><head></head><body><script src='missing.js'></script></body></html>",
            encoding="utf-8",
        )

        report, passed = run_frontend_smoke_tests(self.project_dir)

        self.assertFalse(passed)
        self.assertIn("missing.js", report)

    def test_broken_in_page_anchor_fails(self):
        (self.project_dir / "index.html").write_text(
            "<html><head></head><body><a href='#contact'>Contact</a></body></html>",
            encoding="utf-8",
        )

        report, passed = run_frontend_smoke_tests(self.project_dir)

        self.assertFalse(passed)
        self.assertIn("No element with id='contact'", report)

    def test_tests_explicit_generated_page_instead_of_stale_index(self):
        generated_page = self.project_dir / "generated.html"
        generated_page.write_text(
            "<html><head></head><body><a href='#missing'>Broken</a></body></html>",
            encoding="utf-8",
        )

        report, passed = run_frontend_smoke_tests(self.project_dir, generated_page)

        self.assertFalse(passed)
        self.assertIn("generated.html", report)
        self.assertIn("No element with id='missing'", report)


if __name__ == "__main__":
    unittest.main()
