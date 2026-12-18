"""Artifact Manager — extracts generated files from LLM artifacts and writes them to disk."""

import os
import re
from pathlib import Path

class ArtifactManager:
    @staticmethod
    def get_project_path(project_name: str, base_dir: str = "workspace") -> Path:
        """Return the physical path for the project."""
        safe_name = project_name.replace(" ", "_")
        return Path(base_dir) / safe_name

    @staticmethod
    def create_project(project_name: str, base_dir: str = "workspace") -> Path:
        """Create the project directory."""
        path = ArtifactManager.get_project_path(project_name, base_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def parse_file_blocks(artifact: str) -> list[tuple[str, str]]:
        """Parse an artifact string for FILE: definitions.
        Returns a list of (filename, content) tuples.
        """
        pattern = re.compile(
            r"FILE:\s*(?P<filename>[\w\.\-/]+)\s*\n"
            r"```[a-zA-Z]*\n"
            r"(?P<content>.*?)\n"
            r"```",
            re.DOTALL
        )
        matches = []
        for match in pattern.finditer(artifact):
            matches.append((match.group("filename").strip(), match.group("content")))
        return matches

    @staticmethod
    def save_artifact(filename: str, content: str, project_dir: Path) -> Path:
        """Save a single file to disk."""
        safe_filename = os.path.basename(filename)
        file_path = project_dir / safe_filename
        
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return file_path

    @staticmethod
    def validate_files(file_paths: list[Path]) -> bool:
        """Validate that all files exist and are not empty."""
        for p in file_paths:
            if not p.exists() or p.stat().st_size == 0:
                return False
        return True

    @staticmethod
    def materialize(artifact: str, output_dir: str = "workspace") -> list[str]:
        """Convenience method for existing code. Parses and writes files."""
        project_dir = Path(output_dir)
        project_dir.mkdir(parents=True, exist_ok=True)
        
        written_files = []
        for filename, content in ArtifactManager.parse_file_blocks(artifact):
            saved_path = ArtifactManager.save_artifact(filename, content, project_dir)
            written_files.append(str(saved_path))
            
        return written_files

    @staticmethod
    def ensure_index_page(written_files: list[str], output_dir: str) -> list[str]:
        """Expose the generated HTML page as index.html for the static web server."""
        project_dir = Path(output_dir)
        index_path = project_dir / "index.html"
        html_paths = [Path(path) for path in written_files if Path(path).suffix.lower() == ".html"]
        if not html_paths or index_path in html_paths:
            return written_files

        index_path.write_text(html_paths[0].read_text(encoding="utf-8"), encoding="utf-8")
        return [*written_files, str(index_path)]
