"""
黄金处理时效 — 可视化报告生成

生成可直接汇报的 HTML 报告（嵌入图表），含：
  1. KM 生存曲线（全局 + 按领域）
  2. 风险热力图
  3. 各领域最优阈值一览
  4. 反事实推演表
  5. 领导摘要

依赖: pandas, matplotlib, seaborn (已安装)
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ── 路径 ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "完整报告"

# ── 中文字体 ──
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "WenQuanYi Micro Hei", "Noto Sans CJK SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


# ══════════════════════════════════════════════════
#  1. 读取分析结果
# ══════════════════════════════════════════════════

def load_analysis_data() -> dict:
    """读取黄金处理时效分析输出的 JSON 数据."""
    json_path = REPORT_DIR / "黄金处理时效_viz_data.json"
    if not json_path.exists():
        print(f"[ERROR] 数据文件不存在: {json_path}")
        print("  请先运行 code/11_golden_time_analysis.py")
        sys.exit(1)
    return json.loads(json_path.read_text(encoding="utf-8"))


# ══════════════════════════════════════════════════
#  2. 图表函数
# ══════════════════════════════════════════════════

def plot_km_curves(data: dict) -> str:
    """KM 生存曲线（全局 + 主要领域）."""
    km_curves = data["km_curves"]
    time_bin_uppers = data["time_bin_uppers"]

    # 选择主要领域（转化数最多的 6 个 + 合计）
    main_domains = ["合计"]
    domain_list = [d for d in km_curves if d != "合计"]
    domain_list.sort(key=lambda d: km_curves[d]["总转化数"], reverse=True)
    main_domains.extend(domain_list[:6])

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = sns.color_palette("husl", len(main_domains))

    for i, domain in enumerate(main_domains):
        km = km_curves[domain]
        ax.step(
            km["time_points"],
            km["survival_probs"],
            where="post",
            label=f"{domain} (n={km['总转化数']})",
            color=colors[i],
            linewidth=2,
        )

    ax.set_xlabel("投诉后天数", fontsize=12)
    ax.set_ylabel("生存概率 S(t) — 未转化比例", fontsize=12)
    ax.set_title("投诉→信访 Kaplan-Meier 生存曲线", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 365)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axvline(x=30, color="gray", linestyle="--", alpha=0.5, label="30天")
    ax.axvline(x=60, color="gray", linestyle="--", alpha=0.5, label="60天")
    ax.axvline(x=90, color="gray", linestyle="--", alpha=0.5, label="90天")

    plt.tight_layout()
    return _fig_to_base64(fig)


def plot_hazard_heatmap(data: dict) -> str:
    """风险率热力图（各领域 × 时间区间）."""
    km_curves = data["km_curves"]
    time_labels = data["time_bin_labels"]

    # 领域排序（按总转化数降序）
    domains = sorted(
        [d for d in km_curves if d != "合计"],
        key=lambda d: km_curves[d]["总转化数"],
        reverse=True,
    )

    hazard_matrix = np.array([km_curves[d]["hazard_rates"] for d in domains])

    fig, ax = plt.subplots(figsize=(12, max(6, len(domains) * 0.4)))

    im = ax.imshow(hazard_matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=0.3)

    ax.set_xticks(range(len(time_labels)))
    ax.set_xticklabels(time_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(domains)))
    ax.set_yticklabels([f"{d} ({km_curves[d]['总转化数']})" for d in domains], fontsize=9)
    ax.set_title("各领域 × 时间区间 风险率 h(t) — 红色越深转化风险越高", fontsize=13, fontweight="bold")

    # 在每个格子中标注数值
    for i in range(len(domains)):
        for j in range(len(time_labels)):
            val = hazard_matrix[i, j]
            if val > 0.01:
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7,
                       color="white" if val > 0.15 else "black")

    plt.colorbar(im, ax=ax, shrink=0.6, label="风险率 h(t)")
    plt.tight_layout()
    return _fig_to_base64(fig)


def plot_threshold_bar(data: dict) -> str:
    """各领域最优阈值柱状图."""
    thresholds = data["thresholds"]

    # 排序
    sorted_ths = sorted(thresholds, key=lambda t: t["最优阈值(天)"])

    domains = [t["领域"] for t in sorted_ths]
    days = [t["最优阈值(天)"] for t in sorted_ths]
    ratios = [float(t["理论可预防占比"].strip("%")) / 100 for t in sorted_ths]

    fig, ax1 = plt.subplots(figsize=(12, max(6, len(domains) * 0.35)))

    colors = ["#2ecc71" if d <= 30 else "#f39c12" if d <= 60 else "#e74c3c" for d in days]

    bars = ax1.barh(domains, days, color=colors, alpha=0.8, height=0.6)
    ax1.set_xlabel("建议处理时效（天）", fontsize=11)
    ax1.set_title("各领域建议处理时效阈值", fontsize=14, fontweight="bold")
    ax1.set_xlim(0, 100)

    # 在柱上标注天数
    for bar, day, ratio in zip(bars, days, ratios):
        ax1.text(
            bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
            f"{day}天 (可预防{ratio*100:.0f}%)",
            va="center", fontsize=9,
        )

    # 图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2ecc71", label="≤30天（快速响应）"),
        Patch(facecolor="#f39c12", label="31~60天（中等）"),
        Patch(facecolor="#e74c3c", label="61~90天（长期跟踪）"),
    ]
    ax1.legend(handles=legend_elements, loc="lower right", fontsize=9)

    plt.tight_layout()
    return _fig_to_base64(fig)


def plot_counterfactual_impact(data: dict) -> str:
    """反事实推演柱状图."""
    cf_data = data["counterfactual"]
    if not cf_data:
        return ""

    df = pd.DataFrame(cf_data)
    # 排序
    df = df.sort_values("可预防件数(η=0.5)", ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(5, len(df) * 0.35)))

    bars = ax.barh(
        df["领域"],
        df["可预防件数(η=0.5)"],
        color="#3498db",
        alpha=0.8,
        height=0.6,
    )
    ax.set_xlabel("可预防件数（η=0.5 保守估计）", fontsize=11)
    ax.set_title("反事实推演：设定时效后可避免的转化件数", fontsize=13, fontweight="bold")

    for bar, val in zip(bars, df["可预防件数(η=0.5)"]):
        if val > 0:
            ax.text(
                bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{int(val)}件",
                va="center", fontsize=9,
            )

    total = int(df["可预防件数(η=0.5)"].sum())
    ax.text(
        0.95, 0.02, f"合计可预防: {total} 件",
        transform=ax.transAxes,
        fontsize=11, fontweight="bold",
        ha="right", va="bottom",
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
    )

    plt.tight_layout()
    return _fig_to_base64(fig)


def plot_domain_pie(data: dict) -> str:
    """各领域转化数饼图."""
    km_curves = data["km_curves"]
    domains = [
        (d, km_curves[d]["总转化数"])
        for d in km_curves if d != "合计"
    ]
    domains.sort(key=lambda x: x[1], reverse=True)

    fig, ax = plt.subplots(figsize=(8, 8))
    labels = [f"{d}\n({n}件)" for d, n in domains]
    values = [n for _, n in domains]

    wedges, texts, autotexts = ax.pie(
        values, labels=None, autopct="%1.1f%%",
        startangle=90, pctdistance=0.85,
        colors=sns.color_palette("husl", len(domains)),
    )
    ax.set_title("投诉→信访转化案件分布（按领域）", fontsize=14, fontweight="bold")

    # 图例
    ax.legend(
        wedges, labels,
        loc="center left", bbox_to_anchor=(1, 0.5),
        fontsize=9,
    )

    plt.tight_layout()
    return _fig_to_base64(fig)


# ══════════════════════════════════════════════════
#  辅助函数
# ══════════════════════════════════════════════════

def _fig_to_base64(fig: plt.Figure) -> str:
    """将 matplotlib figure 转化为 HTML base64 内嵌图片."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return f"data:image/png;base64,{img_str}"


def _fmt_pct(val: float) -> str:
    return f"{val*100:.1f}%"


# ══════════════════════════════════════════════════
#  4. HTML 报告生成
# ══════════════════════════════════════════════════

def generate_html(data: dict) -> str:
    """生成完整的 HTML 报告."""
    # 渲染图表
    print("  [1/6] 生成 KM 生存曲线...")
    km_img = plot_km_curves(data)

    print("  [2/6] 生成风险热力图...")
    hazard_img = plot_hazard_heatmap(data)

    print("  [3/6] 生成阈值柱状图...")
    threshold_img = plot_threshold_bar(data)

    print("  [4/6] 生成反事实推演图...")
    cf_img = plot_counterfactual_impact(data)

    print("  [5/6] 生成领域分布饼图...")
    pie_img = plot_domain_pie(data)

    print("  [6/6] 组装 HTML...")

    # 数据摘要
    thresholds = data["thresholds"]
    cf_data = data["counterfactual"]

    # 表格数据
    th_table_rows = ""
    for t in thresholds:
        th_table_rows += f"""
        <tr>
            <td>{t['领域']}</td>
            <td>{t['总转化数']}</td>
            <td>{t['平均转化天数']}</td>
            <td><strong>{t['最优阈值(天)']}天</strong></td>
            <td>{t['理论可预防占比']}</td>
        </tr>"""

    cf_table_rows = ""
    total_preventable = 0
    total_converted = 0
    for c in cf_data:
        total_preventable += c["可预防件数(η=0.5)"]
        total_converted += c["转化信访事项数"]
        cf_table_rows += f"""
        <tr>
            <td>{c['领域']}</td>
            <td>{c['转化信访事项数']}</td>
            <td>{c['阈值(天)']}天</td>
            <td>{c['可预防件数(η=0.5)']}</td>
            <td>{c['可预防占比(η=0.5)']}</td>
            <td style="font-size:0.9em;color:#666;">{c['说明']}</td>
        </tr>"""

    global_th = thresholds[0]["最优阈值(天)"] if thresholds else "—"
    global_ratio = float(thresholds[0]["理论可预防占比"].strip("%")) / 100 if thresholds else 0

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>投诉转信访 — 黄金处理时效分析报告</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: "Microsoft YaHei", "PingFang SC", sans-serif;
          background: #f5f7fa; color: #333; line-height: 1.6; }}
  .header {{ background: linear-gradient(135deg, #1a237e 0%, #283593 50%, #3949ab 100%);
             color: white; padding: 40px 20px; text-align: center; }}
  .header h1 {{ font-size: 28px; margin-bottom: 8px; }}
  .header p {{ font-size: 14px; opacity: 0.9; }}
  .container {{ max-width: 1100px; margin: 0 auto; padding: 20px; }}
  .section {{ background: white; border-radius: 8px; padding: 24px; margin-bottom: 20px;
              box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
  .section h2 {{ font-size: 20px; color: #1a237e; border-left: 4px solid #3949ab;
                  padding-left: 12px; margin-bottom: 16px; }}
  .section h3 {{ font-size: 16px; color: #555; margin: 16px 0 8px; }}
  .highlight {{ background: #e8eaf6; border-left: 4px solid #3949ab; padding: 12px 16px;
                border-radius: 4px; margin: 12px 0; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
           gap: 12px; margin: 16px 0; }}
  .card {{ background: #f8f9ff; border-radius: 8px; padding: 16px; text-align: center; }}
  .card .num {{ font-size: 32px; font-weight: bold; color: #1a237e; }}
  .card .label {{ font-size: 13px; color: #666; margin-top: 4px; }}
  img.chart {{ width: 100%; max-width: 1000px; display: block; margin: 16px auto;
               border-radius: 4px; border: 1px solid #eee; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 14px; }}
  th {{ background: #e8eaf6; color: #1a237e; padding: 10px 12px; text-align: left;
        font-weight: 600; }}
  td {{ padding: 8px 12px; border-bottom: 1px solid #eee; }}
  tr:hover {{ background: #f8f9ff; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 10px;
            font-size: 12px; font-weight: 600; }}
  .badge-green {{ background: #e8f5e9; color: #2e7d32; }}
  .badge-orange {{ background: #fff3e0; color: #e65100; }}
  .badge-red {{ background: #ffebee; color: #c62828; }}
  .methodology {{ background: #f5f5f5; padding: 16px; border-radius: 6px;
                  margin: 12px 0; font-size: 14px; }}
  .methodology ol {{ margin-left: 20px; }}
  .footer {{ text-align: center; padding: 20px; color: #999; font-size: 12px; }}
</style>
</head>
<body>

<div class="header">
  <h1>📊 投诉转信访 · 黄金处理时效分析报告</h1>
  <p>基于 {total_converted} 件已转化案件（{len(thresholds)} 个领域）的生存分析与反事实推演</p>
</div>

<div class="container">

  <!-- 摘要卡片 -->
  <div class="section">
    <h2>📋 核心结论</h2>
    <div class="grid">
      <div class="card">
        <div class="num">{global_th}</div>
        <div class="label">全局参考处理时效（天）</div>
      </div>
      <div class="card">
        <div class="num">{total_preventable}</div>
        <div class="label">保守估计可避免转化（件）</div>
      </div>
      <div class="card">
        <div class="num">{total_preventable/total_converted*100:.1f}%</div>
        <div class="label">占已转化案件比例</div>
      </div>
      <div class="card">
        <div class="num">{total_converted}</div>
        <div class="label">已转化案件总数</div>
      </div>
    </div>
    <div class="highlight">
      <strong>💡 建议：</strong>
      根据不同领域的转化速度差异，设定差异化的处理时效目标。
      对服务类消费（最大领域，转化时间中等）建议 <strong>{global_th}天</strong> 内办结，
      对律师服务等快速转化领域建议更短时效（30-60天）。
      保守估计，落实差异化时效目标可避免约 <strong>{total_preventable} 件</strong> 投诉转化为信访。
    </div>
  </div>

  <!-- 领域分布 -->
  <div class="section">
    <h2>🥧 转化案件领域分布</h2>
    <img class="chart" src="{pie_img}" alt="领域分布饼图">
  </div>

  <!-- KM 生存曲线 -->
  <div class="section">
    <h2>📈 生存曲线：投诉"存活"概率随时间衰减</h2>
    <p style="color:#666;font-size:14px;">
      横轴：投诉后天数。纵轴：尚未转化为信访的比例。
      虚线标记 30天、60天、90天的时间节点。
      曲线下降越快，说明该领域转化越"急迫"。
    </p>
    <img class="chart" src="{km_img}" alt="KM生存曲线">
    <div class="highlight">
      <strong>🔍 解读：</strong>
      全局来看，30天时仍有 64.6% 的投诉未转化，60天时降至 41.1%。
      这意味着 <strong>35.4% 的转化发生在 30 天内</strong>，
      <strong>58.9% 发生在 60 天内</strong>。
      处理时效越短，能在转化"危险期"前拦截的案件越多。
    </div>
  </div>

  <!-- 风险热力图 -->
  <div class="section">
    <h2>🔥 风险热力图：何时转化最危险？</h2>
    <p style="color:#666;font-size:14px;">
      每行是一个领域，每列是一个时间区间。颜色越深（红）表示该区间转化风险越高。
    </p>
    <img class="chart" src="{hazard_img}" alt="风险热力图">
    <div class="highlight">
      <strong>🔍 解读：</strong>
      多数领域的转化风险在 <strong>31~60天</strong> 达到高峰。
      这既是"最危险的窗口期"，也是<strong>黄金处理时效的底线</strong>：
      必须在风险高峰期之前完成处理，才能有效阻断转化路径。
    </div>
  </div>

  <!-- 阈值建议 -->
  <div class="section">
    <h2>🎯 各领域建议处理时效</h2>
    <p style="color:#666;font-size:14px;">
      颜色标注：<span class="badge badge-green">绿色 ≤30天 快速响应</span>
      <span class="badge badge-orange">橙色 31~60天 中等</span>
      <span class="badge badge-red">红色 61~90天 长期跟踪</span>
    </p>
    <img class="chart" src="{threshold_img}" alt="阈值柱状图">

    <h3>详细数据表</h3>
    <table>
      <thead>
        <tr>
          <th>领域</th>
          <th>转化案件数</th>
          <th>平均转化天数</th>
          <th>建议处理时效</th>
          <th>理论可预防占比</th>
        </tr>
      </thead>
      <tbody>
        {th_table_rows}
      </tbody>
    </table>
  </div>

  <!-- 反事实推演 -->
  <div class="section">
    <h2>📉 反事实推演：可避免的转化</h2>
    <p style="color:#666;font-size:14px;">
      假设各领域按建议时效完成处理，且假设只有 <strong>50%</strong> 的案件能因时效改善而避免转化
      （保守估计，充分考虑信访行为的多因素驱动性），计算可避免的转化件数。
    </p>
    <img class="chart" src="{cf_img}" alt="反事实推演图">

    <h3>详细数据表</h3>
    <table>
      <thead>
        <tr>
          <th>领域</th>
          <th>转化案件数</th>
          <th>阈值</th>
          <th>可预防(保守)</th>
          <th>可预防占比</th>
          <th>说明</th>
        </tr>
      </thead>
      <tbody>
        {cf_table_rows}
      </tbody>
    </table>
  </div>

  <!-- 方法论 -->
  <div class="section">
    <h2>📐 方法论</h2>
    <div class="methodology">
      <p><strong>核心思路：生存分析（Kaplan-Meier）</strong></p>
      <p>将"投诉→信访"的转化视为生存分析中的"事件发生"：</p>
      <ol>
        <li><strong>观察起点</strong>：投诉登记日期</li>
        <li><strong>事件</strong>：转化为信访（首次匹配到信访）</li>
        <li><strong>生存函数 S(t)</strong>：投诉在 t 天内未转化为信访的概率</li>
        <li><strong>风险率 h(t)</strong>：给定尚未转化，在第 t 天转化的条件概率</li>
      </ol>
      <p style="margin-top: 8px;"><strong>阈值确定方法（coverage60）</strong></p>
      <ol>
        <li>计算各领域累计转化率 F(t) = 1 - S(t)</li>
        <li>取 F(t) 首次达到 60% 的时间点作为候选阈值</li>
        <li>施加行政可行性约束 [15天, 90天]</li>
        <li>意义：在此时间前完成处理，理论上可覆盖 60% 以上的潜在转化</li>
      </ol>
      <p style="margin-top: 8px;"><strong>反事实推演</strong></p>
      <ol>
        <li>对每个领域，统计在建议阈值之后仍转化的案件数</li>
        <li>乘以有效系数 η=0.5（保守估计），得到可避免转化数</li>
        <li>加总各领域得到全局预期效果</li>
      </ol>
    </div>
  </div>

  <!-- 数据来源 -->
  <div class="section">
    <h2>📦 数据来源</h2>
    <table>
      <tr><td>匹配对总量</td><td>3,785 对（高置信度匹配）</td></tr>
      <tr><td>唯一信访事件</td><td>1,287 件</td></tr>
      <tr><td>统计口径</td><td>初次转化时间统计.csv（领域 × 时间分桶）</td></tr>
      <tr><td>时间跨度</td><td>2022-2026 年</td></tr>
      <tr><td>分析方法</td><td>Kaplan-Meier 离散生存函数 + 帕累托优化 + 反事实推演</td></tr>
    </table>
  </div>

</div>

<div class="footer">
  报告生成时间: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")} &nbsp;|&nbsp;
  黄金处理时效分析 v1.0 &nbsp;|&nbsp;
  数据来源: 12345 投诉 &amp; 信访匹配分析
</div>

</body>
</html>"""
    return html


# ══════════════════════════════════════════════════
#  主流程
# ══════════════════════════════════════════════════

def main() -> None:
    print("=" * 60)
    print("  黄金处理时效 — 可视化报告生成")
    print("=" * 60)

    print("\n[1/1] 加载分析数据...")
    data = load_analysis_data()
    print(f"  已加载 {len(data['km_curves'])} 个领域的 KM 曲线")
    print(f"  已加载 {len(data['thresholds'])} 个领域的阈值分析")
    print(f"  已加载 {len(data['counterfactual'])} 个领域的反事实推演")

    print("\n生成图表...")
    html = generate_html(data)

    output_path = REPORT_DIR / "黄金处理时效_可视化报告.html"
    output_path.write_text(html, encoding="utf-8")
    print(f"\n[OK] 报告已生成: {output_path}")
    print(f"      文件大小: {output_path.stat().st_size / 1024:.1f} KB")

    # 同时导出 PNG 图表到目录
    print("\n提示：HTML 报告中已嵌入所有图表，可直接用浏览器打开。")


if __name__ == "__main__":
    main()
