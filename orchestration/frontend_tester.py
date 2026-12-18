"""Deterministic smoke tests for generated static websites."""
from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.ids: set[str] = set()
        self.references: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        values = dict(attrs)
        if values.get("id"):
            self.ids.add(values["id"])
        if tag == "link" and "stylesheet" in (values.get("rel") or "").lower().split():
            if values.get("href"):
                self.references.append(("stylesheet", values["href"]))
        elif tag == "script" and values.get("src"):
            self.references.append(("script", values["src"]))
        elif tag == "img" and values.get("src"):
            self.references.append(("image", values["src"]))


def run_frontend_smoke_tests(
    project_dir: str | Path,
    page_path: str | Path | None = None,
) -> tuple[str, bool]:
    """Check generated HTML structure, local CSS/JS, and in-page anchors."""
    root = Path(project_dir)
    pages = sorted(root.glob("*.html"))
    index = root / "index.html"
    page = Path(page_path) if page_path else (index if index.is_file() else (pages[0] if pages else None))
    results: list[tuple[str, str, str]] = []
    warnings: list[str] = []

    if page is None:
        results.append(("HTML page exists", "FAIL", "No .html file found"))
        return _render_report(results, warnings), False

    content = page.read_text(encoding="utf-8")
    parser = _PageParser()
    parser.feed(content)
    parser.close()

    results.append(("HTML page exists", "PASS", str(page.name)))
    for tag in ("html", "head", "body"):
        passed = f"<{tag}" in content.lower() and f"</{tag}>" in content.lower()
        results.append((f"{tag} element is closed", "PASS" if passed else "FAIL",
                        "" if passed else f"Missing opening or closing {tag} tag"))

    for kind, reference in parser.references:
        parts = urlsplit(reference)
        if parts.scheme or reference.startswith("//") or not parts.path:
            continue
        target = (page.parent / parts.path).resolve()
        if kind == "image" and not target.is_file():
            warnings.append(f"Image asset not found: {reference}")
            continue
        passed = target.is_file()
        results.append((f"{kind} reference resolves", "PASS" if passed else "FAIL",
                        reference if not passed else ""))

    for href in _anchor_references(content):
        passed = href in parser.ids
        results.append((f"Anchor #{href} has a target", "PASS" if passed else "FAIL",
                        "" if passed else f"No element with id={href!r}"))

    return _render_report(results, warnings), all(status == "PASS" for _, status, _ in results)


def _anchor_references(content: str) -> list[str]:
    class AnchorParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.anchors: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "a":
                href = dict(attrs).get("href", "")
                if href.startswith("#") and len(href) > 1:
                    self.anchors.append(href[1:])

    parser = AnchorParser()
    parser.feed(content)
    parser.close()
    return parser.anchors


def _render_report(results: list[tuple[str, str, str]], warnings: list[str]) -> str:
    passed = sum(status == "PASS" for _, status, _ in results)
    failed = sum(status == "FAIL" for _, status, _ in results)
    lines = [
        "# Frontend smoke test report",
        "",
        f"**Result:** {'PASS' if failed == 0 else 'FAIL'} ({passed} passed, {failed} failed)",
        "",
        "| Check | Result | Details |",
        "|---|---|---|",
    ]
    lines.extend(
        f"| {name} | {status} | {detail.replace('|', '\\|')} |"
        for name, status, detail in results
    )
    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in warnings)
    lines.append("")
    return "\n".join(lines)
