"""Build reports/technical_report.pdf from reports/technical_report.md via headless browser."""

from __future__ import annotations

import base64
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_MD = PROJECT_ROOT / "reports" / "technical_report.md"
REPORT_PDF = PROJECT_ROOT / "reports" / "technical_report.pdf"

BROWSER_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]


def _find_browser() -> str:
    for candidate in BROWSER_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    for name in ("msedge", "chrome", "google-chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError("No headless Chromium/Edge browser found to render PDF.")


def _inline_md(text: str) -> str:
    escaped = html.escape(text)
    escaped = escaped.replace(r"\$", "$")
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    escaped = escaped.replace(r"$\ge$", "&ge;").replace(r"$\le$", "&le;")
    escaped = escaped.replace(r"$\rightarrow$", "&rarr;").replace(r"$\in$", "&isin;")
    escaped = escaped.replace(r"$\neq$", "&ne;")
    return escaped


def _image_to_data_uri(md_path: Path, rel_src: str) -> str:
    img_path = (md_path.parent / rel_src).resolve()
    encoded = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def markdown_to_html(md_text: str, md_path: Path) -> str:
    """Convert structured report markdown (headings, lists, tables, images) to styled HTML."""
    lines = md_text.splitlines()
    blocks: list[str] = []
    i = 0

    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue

        if line.strip() == "---":
            blocks.append("<hr>")
            i += 1
            continue

        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            title = line[level:].strip()
            blocks.append(f"<h{level}>{_inline_md(title)}</h{level}>")
            i += 1
            continue

        img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line.strip())
        if img_match:
            alt, src = img_match.group(1), img_match.group(2)
            data_uri = _image_to_data_uri(md_path, src)
            blocks.append(
                f'<figure><img src="{data_uri}" alt="{html.escape(alt)}">'
                f"<figcaption>{html.escape(alt)}</figcaption></figure>"
            )
            i += 1
            continue

        if line.lstrip().startswith("|") and i + 1 < len(lines) and "---" in lines[i + 1]:
            table_lines: list[str] = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            headers = [c.strip() for c in table_lines[0].strip().strip("|").split("|")]
            body_rows = [
                [c.strip() for c in r.strip().strip("|").split("|")]
                for r in table_lines[2:]
            ]
            th_html = "".join(f"<th>{_inline_md(h)}</th>" for h in headers)
            tr_html = "".join(
                "<tr>" + "".join(f"<td>{_inline_md(c)}</td>" for c in row) + "</tr>"
                for row in body_rows
            )
            blocks.append(f"<table><thead><tr>{th_html}</tr></thead><tbody>{tr_html}</tbody></table>")
            continue

        if re.match(r"^[-*]\s+", line) or re.match(r"^\d+\.\s+", line):
            ordered = bool(re.match(r"^\d+\.\s+", line))
            tag = "ol" if ordered else "ul"
            items: list[str] = []
            pattern = r"^\d+\.\s+" if ordered else r"^[-*]\s+"
            while i < len(lines) and (re.match(pattern, lines[i]) or lines[i].startswith("  ")):
                curr = lines[i].strip()
                if re.match(r"^(\d+\.|[-*])\s+", curr):
                    item_txt = re.sub(r"^(\d+\.|[-*])\s+", "", curr)
                    items.append(item_txt)
                elif items:
                    items[-1] += " " + curr
                i += 1
            li_html = "".join(f"<li>{_inline_md(it)}</li>" for it in items)
            blocks.append(f"<{tag}>{li_html}</{tag}>")
            continue

        para_lines = [line]
        i += 1
        while (
            i < len(lines)
            and lines[i].strip()
            and not lines[i].startswith("#")
            and not lines[i].lstrip().startswith("|")
            and not re.match(r"^([-*]|\d+\.)\s+", lines[i])
            and lines[i].strip() != "---"
        ):
            para_lines.append(lines[i].rstrip())
            i += 1
        blocks.append(f"<p>{_inline_md(' '.join(para_lines))}</p>")

    body = "\n".join(blocks)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Technical Report – Loan Collection Conversation Analysis</title>
<style>
  @page {{
    size: A4;
    margin: 16mm 15mm 16mm 15mm;
  }}
  body {{
    font-family: "Segoe UI", Arial, sans-serif;
    color: #1f2937;
    font-size: 10.2pt;
    line-height: 1.48;
    max-width: 900px;
    margin: 0 auto;
  }}
  h1 {{
    font-size: 18pt;
    color: #163a5f;
    border-bottom: 2px solid #2b5c8f;
    padding-bottom: 6px;
    margin-bottom: 10px;
  }}
  h2 {{
    font-size: 13pt;
    color: #1d4ed8;
    margin-top: 18px;
    margin-bottom: 6px;
    border-bottom: 1px solid #dbeafe;
    padding-bottom: 3px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 11pt;
    color: #1f2937;
    margin-top: 12px;
    margin-bottom: 4px;
    page-break-after: avoid;
  }}
  p, li {{
    margin-top: 4px;
    margin-bottom: 5px;
  }}
  code {{
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    font-family: Consolas, monospace;
    font-size: 9.2pt;
  }}
  hr {{
    border: 0;
    border-top: 1px solid #cbd5e1;
    margin: 12px 0;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px 0;
    font-size: 8.8pt;
    page-break-inside: avoid;
  }}
  th {{
    background: #1e3a5f;
    color: #ffffff;
    text-align: left;
    padding: 6px 7px;
  }}
  th code {{
    background: rgba(255, 255, 255, 0.18);
    color: #ffffff;
  }}
  td {{
    border: 1px solid #cbd5e1;
    padding: 5px 7px;
  }}
  tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  figure {{
    margin: 14px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  figure img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
  }}
  figcaption {{
    font-size: 8.8pt;
    color: #475569;
    margin-top: 4px;
    font-style: italic;
  }}
</style>
</head>
<body>
{body}
</body>
</html>"""


def main() -> int:
    md_text = REPORT_MD.read_text(encoding="utf-8")
    html_str = markdown_to_html(md_text, REPORT_MD)
    browser = _find_browser()

    with tempfile.TemporaryDirectory() as tmp_dir:
        html_path = Path(tmp_dir) / "technical_report.html"
        html_path.write_text(html_str, encoding="utf-8")

        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--print-to-pdf={REPORT_PDF}",
            "--no-pdf-header-footer",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True)

    print(f"Generated {REPORT_PDF} ({REPORT_PDF.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
