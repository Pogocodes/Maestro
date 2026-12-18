"""Developer Agent — generates real engineering artifacts using Qwen3:8b.

The Developer receives a task and relevant blackboard context, then produces
a useful engineering artifact: requirements doc, architecture, database schema,
API design, code, etc.

It does NOT simply return "Task completed." — it generates actual content.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from agents.base_agent import AgentConfig, BaseAgent

if TYPE_CHECKING:
    from llm.ollama_client import OllamaClient


DEVELOPER_SYSTEM = """You are the Developer Agent in the Maestro framework.
Your objective: Generate production-quality engineering artifacts (docs, specs, or code) for the assigned task.

Rules:
1. Generate COMPLETE, concise files. Do NOT use placeholders like "..." or "more code here".
2. Do NOT truncate files. If you generate HTML/CSS/JS, ensure all tags are closed and logic is complete.
3. Keep the project reasonably small but functional. Use plain HTML/CSS/JavaScript for static websites.
4. Name the main website page index.html. Do not reference local images, fonts, or other assets unless you also return those files. Prefer CSS styling or inline SVG for visuals.
5. Do not just describe code, provide the actual code.
6. You MUST return each file using this EXACT structured format:

FILE: index.html
```html
<!DOCTYPE html>
<html>...</html>
```

FILE: styles.css
```css
body { ... }
```

7. For markdown artifacts (like requirements or design), do the same:

FILE: requirements.md
```markdown
# Requirements
...
```

8. Generate ONLY the FILE blocks. Do not add conversational text outside them.
"""

class DeveloperAgent(BaseAgent):
    """LLM-powered developer that generates real engineering artifacts."""

    def __init__(self, llm: "OllamaClient") -> None:
        config = AgentConfig(
            name="DeveloperAgent",
            role="Senior Software Engineer",
            objective="Generate detailed, production-quality engineering artifacts",
            capabilities=["frontend", "frontend_design", "html", "css", "javascript", "backend", "python_backend", "api_design", "database", "implementation", "coding", "integration"],
            constraints=[
                "Generate actual content, not placeholders",
                "Be specific to the project context",
                "Match output format to task type",
                "Prefer concise engineering artifacts over generating hundreds of lines of code.",
                "Ensure outputs are complete and not truncated.",
                "Return files using the FILE format ONLY."
            ],
            output_schema=DEVELOPER_SYSTEM,
        )
        super().__init__(config, llm)
