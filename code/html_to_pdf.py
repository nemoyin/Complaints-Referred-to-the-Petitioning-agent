"""Convert HTML dashboard to 3-page PDF (exclude warning system tab)"""
import os

DATA_DIR = r"E:\mysql\专项数据分析\投诉转信访0620"
html_path = os.path.join(DATA_DIR, "outputs", "综合仪表盘.html")
pdf_path = os.path.join(DATA_DIR, "outputs", "综合仪表盘_v2.pdf")

from playwright.sync_api import sync_playwright

print(f"Input:  {html_path}")

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1920, "height": 1080})

    page.goto(f"file:///{html_path.replace(chr(92), '/')}", wait_until="networkidle", timeout=60000)
    page.wait_for_timeout(5000)

    canvases = page.evaluate("document.querySelectorAll('canvas').length")
    print(f"  Canvas elements: {canvases}")

    # ============ Reorganize page for PDF ============
    page.evaluate("""
        // 1. Hide tab buttons
        document.querySelector('.tabs').style.display = 'none';

        // 2. Hide tab 3 (warning system) completely
        document.getElementById('tab3').style.display = 'none';

        // 3. Show tabs 0,1,2 as sequential sections
        var tabs = [document.getElementById('tab0'), document.getElementById('tab1'), document.getElementById('tab2')];
        tabs.forEach(function(t) {
            t.style.display = 'block';
            t.style.position = '';
            t.style.visibility = '';
        });

        // 4. Add chapter title headers before tab1 and tab2
        var chapterTitles = ['数据看板', '模型评估'];
        var targetTabs = [document.getElementById('tab1'), document.getElementById('tab2')];
        targetTabs.forEach(function(tab, i) {
            var titleDiv = document.createElement('div');
            titleDiv.className = 'chapter-title';
            titleDiv.innerHTML = '<h1 style="font-size:28px;color:#63b3ed;text-align:center;padding:30px 0 16px;border-bottom:3px solid #3182ce;margin-bottom:20px">' + chapterTitles[i] + '</h1>';
            tab.insertBefore(titleDiv, tab.firstChild);
        });

        // 5. Add page breaks: new page before tab1 and tab2
        document.getElementById('tab1').style.pageBreakBefore = 'always';
        document.getElementById('tab2').style.pageBreakBefore = 'always';

        // 6. Prevent chart cuts: add page-break-inside avoid on all panels
        document.querySelectorAll('.panel').forEach(function(p) {
            p.style.pageBreakInside = 'avoid';
        });
        document.querySelectorAll('.row').forEach(function(r) {
            r.style.pageBreakInside = 'avoid';
        });

        // 7. Resize all charts after making them visible
        setTimeout(function() {}, 100);
    """)

    page.wait_for_timeout(2000)

    # Resize all visible charts (tabs 0,1,2 only)
    page.evaluate("""
        var chartIds = ['c1-domain','c1-cycle','c1-ntimes','c1-ndays','c1-companies',
                        'c2-importance','c2-dist','c2-scatter-ee','c2-scatter-de','c2-proba','c2-radar'];
        chartIds.forEach(function(id) {
            var dom = document.getElementById(id);
            if (dom) {
                var inst = echarts.getInstanceByDom(dom);
                if (inst) inst.resize();
            }
        });
    """)
    page.wait_for_timeout(1000)

    page.pdf(
        path=pdf_path,
        format="A3",
        landscape=True,
        print_background=True,
        margin={"top": "8mm", "bottom": "8mm", "left": "6mm", "right": "6mm"},
        scale=0.82,
        display_header_footer=False,
    )

    browser.close()

size_kb = os.path.getsize(pdf_path) / 1024
print(f"\nPDF saved: {pdf_path}")
print(f"Size: {size_kb:.0f} KB")
print("Pages: 3 (项目介绍 + 数据看板 + 模型评估)")
