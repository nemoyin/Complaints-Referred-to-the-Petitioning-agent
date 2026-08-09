"""
PDF report generation using Playwright (headless Chromium).

Converts HTML report to PDF. Uses the existing Playwright installation
from code/html_to_pdf.py patterns.

Design doc §13: PDF export for analysis reports.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from .config import get_output_dir


def html_to_pdf(
    html_content: str,
    output_path: Path,
    landscape: bool = False,
    format: str = "A3",
    scale: float = 0.85,
) -> Path:
    """Convert HTML string to PDF using Playwright.

    Args:
        html_content: Full HTML document as string.
        output_path: Where to save the PDF file.
        landscape: Use landscape orientation.
        format: Paper format (A3, A4, Letter, etc.).
        scale: Render scale factor (0-1).

    Returns:
        Path to the generated PDF file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    async def _convert() -> None:
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            await page.set_content(html_content, wait_until="networkidle")
            await page.pdf(
                path=str(output_path),
                format=format,
                landscape=landscape,
                scale=scale,
                margin={"top": "8mm", "bottom": "8mm", "left": "6mm", "right": "6mm"},
                print_background=True,
            )
            await browser.close()

    try:
        asyncio.get_event_loop()
        asyncio.run(_convert())
    except RuntimeError:
        # Already in an event loop (e.g., uvicorn)
        import nest_asyncio
        nest_asyncio.apply()
        asyncio.get_event_loop().run_until_complete(_convert())

    return output_path


def build_report_html_from_data(report_data: dict[str, Any], task_name: str = "") -> str:
    """Build a printable HTML report from structured 9-table report data.

    Args:
        report_data: Enhanced report data dict from reports.py.
        task_name: Task display name for the report header.

    Returns:
        Full HTML document string.
    """
    tables_html = ""

    table_titles = [
        "表1: 按类型统计转化率",
        "表2: 从初次投诉转化为初次信访的时间",
        "表3: 转化为初次信访前的投诉次数",
        "表4: 转化为信访的投诉主体年龄分布",
        "表5: 按类型统计高频词",
        "表6: 按类型统计初次登记层级",
        "表7: 按类型统计初访化解率",
        "表8: 按类型统计初访转重复访",
        "表9: 按类型统计重复访登记层级变化",
    ]

    table_keys = [
        "conversion_rate", "time_to_petition", "complaint_counts",
        "age_distribution", "top_keywords", "registration_level",
        "resolution_rate", "repeat_visits", "repeat_level_changes",
    ]

    for i, (title, key) in enumerate(zip(table_titles, table_keys)):
        data = report_data.get(key, [])
        tables_html += f'<div class="page-break"></div>\n'
        tables_html += f'<h2>{title}</h2>\n'

        if not data:
            tables_html += '<p class="no-data">暂无数据</p>\n'
            continue

        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
            headers = list(data[0].keys())
            tables_html += '<table><thead><tr>'
            for h in headers:
                tables_html += f'<th>{h}</th>'
            tables_html += '</tr></thead><tbody>'
            for row in data:
                tables_html += '<tr>'
                for h in headers:
                    val = row.get(h, "")
                    if isinstance(val, float):
                        val = f"{val:.2f}"
                    tables_html += f'<td>{val}</td>'
                tables_html += '</tr>'
            tables_html += '</tbody></table>\n'
        elif isinstance(data, dict):
            tables_html += '<table><tbody>'
            for k, v in data.items():
                tables_html += f'<tr><td>{k}</td><td>{v}</td></tr>'
            tables_html += '</tbody></table>\n'

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>投诉转信访分析报告 — {task_name}</title>
  <style>
    @page {{ size: A3 landscape; margin: 10mm; }}
    body {{ font-family: 'Microsoft YaHei', 'SimSun', Arial, sans-serif; font-size: 11px; color: #1f2937; }}
    h1 {{ font-size: 18px; text-align: center; margin-bottom: 4px; }}
    .subtitle {{ text-align: center; color: #6b7280; font-size: 12px; margin-bottom: 20px; }}
    h2 {{ font-size: 14px; margin: 20px 0 8px; padding: 4px 8px; background: #f3f4f6; border-left: 4px solid #2563eb; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 10px; margin: 8px 0; }}
    th, td {{ border: 1px solid #d1d5db; padding: 5px 6px; text-align: left; }}
    th {{ background: #f9fafb; font-weight: 600; }}
    tr:nth-child(even) td {{ background: #fafafa; }}
    .no-data {{ color: #9ca3af; font-style: italic; padding: 10px; }}
    .page-break {{ page-break-before: always; }}
    @media print {{
      .page-break {{ page-break-before: always; }}
    }}
  </style>
</head>
<body>
  <h1>投诉转信访匹配分析报告</h1>
  <div class="subtitle">任务: {task_name} | 生成时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M')}</div>
  {tables_html}
</body>
</html>"""


def generate_report_pdf(task_id: int, task_name: str = "") -> dict[str, str]:
    """Generate PDF report for a task.

    Args:
        task_id: Task ID to generate report for.
        task_name: Optional display name for the report.

    Returns:
        Dict with keys: pdf_path, html_path, status.
    """
    from .reports import get_enhanced_report_data

    output_dir = get_output_dir(task_id)
    report_dir = output_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    try:
        report_data = get_enhanced_report_data(task_id)
    except FileNotFoundError as e:
        return {"status": "error", "message": str(e), "pdf_path": "", "html_path": ""}
    except Exception as e:
        return {"status": "error", "message": str(e), "pdf_path": "", "html_path": ""}

    # Build HTML
    html_content = build_report_html_from_data(report_data, task_name or f"Task#{task_id}")

    # Save HTML
    html_path = report_dir / "report_print.html"
    html_path.write_text(html_content, encoding="utf-8")

    # Convert to PDF
    pdf_path = report_dir / "report.pdf"
    try:
        html_to_pdf(html_content, pdf_path, landscape=True)
    except Exception as e:
        # Try without Playwright if not available
        return {
            "status": "partial",
            "message": f"PDF生成失败(Playwright不可用): {e}。HTML报告已生成。",
            "pdf_path": "",
            "html_path": str(html_path),
        }

    return {
        "status": "ok",
        "pdf_path": str(pdf_path),
        "html_path": str(html_path),
    }
