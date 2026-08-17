#!/usr/bin/env python3
"""Generate the packaged HTML version of the GraphSC research report."""

from __future__ import annotations

import html
import importlib.util
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "research_report_20260817_graph_semantic_cache.md"
OUTPUT = ROOT / "research_report_20260817_graph_semantic_cache.html"
SKILL_ROOT = Path("/Users/fergusj/.agents/skills/deep-research")
TEMPLATE = SKILL_ROOT / "templates/mckinsey_report_template.html"
CONVERTER = SKILL_ROOT / "scripts/md_to_html.py"


def load_converter():
    spec = importlib.util.spec_from_file_location("deep_research_md_to_html", CONVERTER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load converter: {CONVERTER}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def protect_fenced_code(markdown: str) -> str:
    """Protect fenced blocks from the lightweight skill Markdown converter."""

    def replace(match: re.Match[str]) -> str:
        language = html.escape(match.group(1).strip())
        code = html.escape(match.group(2).strip("\n"))
        return f'<pre class="code-block"><code class="language-{language}">{code}</code></pre>'

    return re.sub(r"```([^\n]*)\n(.*?)```", replace, markdown, flags=re.DOTALL)


def bibliography_html(markdown: str) -> str:
    entries = []
    for block in re.split(r"\n\s*\n", markdown.strip()):
        match = re.match(r"\[(\d+)\]\s+(.*)", block, flags=re.DOTALL)
        if not match:
            continue
        number, text = match.groups()
        url_match = re.search(r"(https?://[^\s]+)", text)
        if url_match:
            url = url_match.group(1).rstrip(".,")
            before = text[: url_match.start()]
            after = text[url_match.end() :]
            rendered = (
                html.escape(before)
                + f'<a href="{html.escape(url, quote=True)}" target="_blank">{html.escape(url)}</a>'
                + html.escape(after)
            )
        else:
            rendered = html.escape(text)
        entries.append(
            f'<div class="bib-entry"><span class="bib-number">[{number}]</span> {rendered}</div>'
        )
    return '<div class="bibliography-content">' + "\n".join(entries) + "</div>"


def main() -> None:
    markdown = REPORT.read_text()
    before_bibliography, remainder = markdown.split("## Bibliography", 1)
    bibliography, after_bibliography = remainder.split("## Appendix: Methodology", 1)

    converter = load_converter()
    main_content = converter._convert_content_section(
        protect_fenced_code(before_bibliography)
    )
    appendix_content = converter._convert_content_section(
        protect_fenced_code("## Appendix: Methodology" + after_bibliography)
    )
    bib = bibliography_html(bibliography)
    content = (
        main_content
        + '\n<div class="bibliography"><div class="section-title">Bibliography</div>'
        + bib
        + "</div>\n"
        + appendix_content
    )

    title_match = re.search(r"^# (.+)$", markdown, flags=re.MULTILINE)
    if not title_match:
        raise RuntimeError("Report title is missing")
    title = title_match.group(1)

    dashboard = """
        <div class="metrics-dashboard">
            <div class="metric"><span class="metric-number">3</span><span class="metric-label">Lookup states</span></div>
            <div class="metric"><span class="metric-number">17</span><span class="metric-label">Primary sources</span></div>
            <div class="metric"><span class="metric-number">8</span><span class="metric-label">Planned ablations</span></div>
            <div class="metric"><span class="metric-number">0</span><span class="metric-label">New services for MVP</span></div>
        </div>
    """

    document = TEMPLATE.read_text()
    # Place the bibliography between the recommendations and methodology, as
    # required by the report structure, rather than at the template's end.
    document = re.sub(
        r'\s*<div class="bibliography">\s*<div class="section-title">Bibliography</div>\s*\{\{BIBLIOGRAPHY\}\}\s*</div>',
        "",
        document,
        flags=re.DOTALL,
    )
    replacements = {
        "{{TITLE}}": html.escape(title),
        "{{DATE}}": "2026-08-17",
        "{{SOURCE_COUNT}}": "17",
        "{{METRICS_DASHBOARD}}": dashboard,
        "{{CONTENT}}": content,
        "{{BIBLIOGRAPHY}}": "",
    }
    for marker, value in replacements.items():
        document = document.replace(marker, value)

    print_css = """
        <style>
            .code-block { background: #f3f4f6; border-left: 3px solid #003d5c; padding: 12px; overflow-wrap: anywhere; white-space: pre-wrap; }
            @page { size: A4; margin: 16mm 14mm 17mm; }
            @media print {
                body { font-size: 10.5pt; line-height: 1.42; }
                .container { max-width: none; }
                .header { padding: 16px 24px; }
                .content { padding: 16px 24px; }
                .section-title { break-after: avoid; }
                .subsection-title, .subsubsection-title { break-after: avoid; }
                table, pre, .bib-entry { break-inside: avoid; }
                a { color: #003d5c; text-decoration: none; }
            }
        </style>
    """
    document = document.replace("</head>", print_css + "\n</head>")
    OUTPUT.write_text(document)


if __name__ == "__main__":
    main()
