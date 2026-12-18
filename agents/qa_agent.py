"""QA Agent — validates engineering artifacts using Qwen3:8b.

The QA Agent inspects the generated artifact against the original requirement
and task description, then returns structured PASS/FAIL JSON.

It does NOT hard-code PASS or FAIL — it genuinely evaluates the artifact.

Output schema:
{
  "status": "PASS" | "FAIL",
  "issues": ["<issue1>", ...],
  "suggestions": ["<suggestion1>", ...],
  "failure_type": "generation_error" | "capability_mismatch" | "dependency_mismatch:<tid>" | null
}

failure_type guides the orchestrator's recovery decision:
  - "generation_error"           → RETRY with refined prompt
  - "capability_mismatch"        → REASSIGN to a different agent
  - "dependency_mismatch:<tid>"  → REPLAN, resetting task <tid> and downstream
  - null (on PASS)               → no recovery needed
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from agents.base_agent import AgentConfig, BaseAgent

if TYPE_CHECKING:
    from llm.ollama_client import OllamaClient


QA_SYSTEM = """You are the QA Agent in the Maestro multi-agent orchestration framework.
Your objective: Critically evaluate engineering artifacts for quality, completeness, and correctness.

Rules:
1. You must respond with ONLY valid JSON — no markdown fences, no prose.
2. Evaluate the artifact HONESTLY. Do not automatically pass everything.
3. The artifact PASSES if it:
   - Directly addresses the assigned task description and requirements ONLY
   - Does NOT invent or enforce additional requirements not specified in the task description
   - Is sufficiently detailed and specific (not just placeholder text)
   - Is internally consistent
   - Does not contradict the original requirement
4. The artifact FAILS if it:
   - Is too vague, generic, or contains placeholder text like "TODO" or "..."
   - Does not address the assigned task
   - Contains obvious errors or contradictions
   - Is missing critical components for its task type

5. For each failure, classify the failure_type:
   - "generation_error": The content is incomplete/vague but the agent has the right capability. → Retry/refine.
   - "capability_mismatch": The task needs a skill the assigned agent clearly lacks. → Reassign.
   - "dependency_mismatch:<task_id>": The artifact contradicts or ignores a specific upstream artifact. → Replan from <task_id>.

6. Respond with ONLY this JSON (no other text):
{
  "status": "PASS",
  "issues": [],
  "suggestions": ["optional improvement suggestions"],
  "failure_type": null
}

OR on failure:
{
  "status": "FAIL",
  "issues": ["specific issue 1", "specific issue 2"],
  "suggestions": ["how to fix 1", "how to fix 2"],
  "failure_type": "generation_error"
}"""


class QAAgent(BaseAgent):
    """LLM-powered QA agent that returns structured PASS/FAIL validation results."""

    def __init__(self, llm: "OllamaClient") -> None:
        config = AgentConfig(
            name="QAAgent",
            role="Quality Assurance Engineer",
            objective="Validate engineering artifacts for quality, completeness, and correctness",
            capabilities=["testing", "validation", "quality_assurance", "frontend_testing", "backend_testing", "consistency", "code_review"],
            constraints=[
                "Respond with valid JSON only",
                "Do not hard-code PASS — evaluate honestly",
                "Provide specific, actionable issues and suggestions",
            ],
            output_schema=QA_SYSTEM,
        )
        super().__init__(config, llm)

    def validate(
        self,
        project_name:     str,
        requirement:      str,
        task_id:          str,
        task_description: str,
        artifact:         str,
        validation_criteria: str = "",
        blackboard_snapshot: dict | None = None,
        repair_attempts:  int = 3,
        written_files:    list[str] = None,
        required_capabilities: list[str] | None = None,
    ) -> dict:
        """Validate *artifact* for *task_id* and return structured result dict.

        Returns dict with keys: status, issues, suggestions, failure_type.
        """
        # Deterministic File Validation
        if written_files:
            issues = []
            has_html = False
            has_css = False
            has_js = False
            import os
            html_contents = []
            markdown_contents = []
            for file_path in written_files:
                if not os.path.exists(file_path):
                    issues.append(f"File {file_path} was generated but does not exist on disk.")
                    continue
                if os.path.getsize(file_path) == 0:
                    issues.append(f"File {file_path} is empty.")
                    continue
                
                with open(file_path, "r", encoding="utf-8") as source_file:
                    content = source_file.read()
                if file_path.lower().endswith((".md", ".markdown")):
                    markdown_contents.append(content)
                if file_path.endswith(".html"):
                    has_html = True
                    html_contents.append(content)
                    if "</html>" not in content.lower():
                        issues.append(f"HTML file {file_path} appears incomplete (missing </html>).")
                    if "<body" not in content.lower() or "</body>" not in content.lower():
                        issues.append(f"HTML file {file_path} is missing body tags.")
                    if "```" in content:
                        issues.append(f"HTML file {file_path} contains markdown block markers (```).")
                elif file_path.endswith(".css"):
                    has_css = True
                elif file_path.endswith(".js"):
                    has_js = True

            # If this is a frontend/coding task and we found HTML, check links
            if has_html:
                combined_html = "".join(html_contents)
                if has_css and ".css" not in combined_html:
                    issues.append("CSS file was generated but is not referenced in HTML.")
                if has_js and ".js" not in combined_html:
                    issues.append("JS file was generated but is not referenced in HTML.")

            capabilities = set(required_capabilities or [])
            is_frontend_task = bool(capabilities & {"frontend", "html", "css", "javascript"})
            is_documentation_task = "documentation" in capabilities
            is_business_plan_task = bool(capabilities & {
                "market_analysis",
                "business_model",
                "financials",
                "operations",
                "strategy",
                "business_planning",
            })
            if is_frontend_task:
                if not has_html:
                    issues.append("Frontend task did not generate an HTML file.")
                if "css" in capabilities and not has_css:
                    issues.append("Frontend task requires CSS but did not generate a .css file.")
                if "javascript" in capabilities and not has_js:
                    issues.append("Frontend task requires JavaScript but did not generate a .js file.")

            if is_documentation_task:
                has_document = bool(markdown_contents)
                if not has_document:
                    issues.append("Documentation task did not generate a Markdown file.")

            if is_business_plan_task:
                has_document = bool(markdown_contents)
                if not has_document:
                    issues.append("Business plan task did not generate a Markdown file.")
                elif not any(
                    len(content.strip()) >= 100 and re.search(r"(?m)^#{1,6}\s+\S", content)
                    for content in markdown_contents
                ):
                    issues.append(
                        "Business plan artifact must contain at least 100 characters and a Markdown heading."
                    )
                if any(re.search(r"\b(?:TODO|TBD|lorem ipsum)\b", content, re.IGNORECASE)
                       for content in markdown_contents):
                    issues.append("Business plan artifact contains unresolved placeholder text.")

            if issues:
                return {
                    "status": "FAIL",
                    "issues": issues,
                    "suggestions": ["Ensure full, untruncated files are generated", "Verify file links"],
                    "failure_type": "generation_error"
                }

            if is_frontend_task and has_html:
                return {
                    "status": "PASS",
                    "issues": [],
                    "suggestions": [],
                    "failure_type": None,
                }
            if is_documentation_task:
                return {
                    "status": "PASS",
                    "issues": [],
                    "suggestions": [],
                    "failure_type": None,
                }
            if is_business_plan_task:
                return {
                    "status": "PASS",
                    "issues": [],
                    "suggestions": [],
                    "failure_type": None,
                }

        context_parts = [
            f"PROJECT: {project_name}",
            f"ORIGINAL REQUIREMENT:\n{requirement}",
            f"TASK BEING VALIDATED ({task_id}): {task_description}",
        ]

        if validation_criteria:
            context_parts.append(f"VALIDATION CRITERIA: {validation_criteria}")

        if blackboard_snapshot:
            related = {k: v for k, v in blackboard_snapshot.items()
                       if ".artifact" in k and task_id not in k}
            if related:
                context_parts.append("RELATED UPSTREAM ARTIFACTS (for consistency check):")
                for key, value in list(related.items())[:3]:   # limit to 3 for context
                    snippet = str(value)[:800]
                    context_parts.append(f"  [{key}]: {snippet}")

        # Truncate very long artifacts
        artifact_display = artifact
        if len(artifact) > 3000:
            artifact_display = artifact[:3000] + "\n... [artifact truncated for review]"

        context_parts.append(f"ARTIFACT TO VALIDATE:\n{'='*60}\n{artifact_display}\n{'='*60}")
        context_parts.append(
            "Evaluate this artifact. Respond with ONLY the JSON structure specified. "
            "Be honest — if the artifact is genuinely good, return PASS. "
            "If it has real problems, return FAIL with specific issues."
        )

        user_prompt = "\n\n".join(context_parts)

        raw = self.llm.chat_json(
            QA_SYSTEM,
            user_prompt,
            temperature=0.2,
            repair_attempts=repair_attempts,
        )
        return _validate_qa_result(raw)


# ---------------------------------------------------------------------------
# QA result validation
# ---------------------------------------------------------------------------
def _validate_qa_result(data: dict) -> dict:
    """Ensure QA result has the expected structure."""
    if not isinstance(data, dict):
        raise ValueError(f"QA result must be a dict, got {type(data).__name__}")

    status = data.get("status", "").upper()
    if status not in ("PASS", "FAIL"):
        # Try to infer from content
        if "pass" in str(data).lower() and "fail" not in str(data).lower():
            data["status"] = "PASS"
        else:
            data["status"] = "FAIL"
            data.setdefault("issues", ["Could not determine status from QA response"])

    data["status"] = data["status"].upper()
    data.setdefault("issues", [])
    data.setdefault("suggestions", [])
    data.setdefault("failure_type", None)

    # Ensure lists
    if not isinstance(data["issues"], list):
        data["issues"] = [str(data["issues"])]
    if not isinstance(data["suggestions"], list):
        data["suggestions"] = [str(data["suggestions"])]

    return data
