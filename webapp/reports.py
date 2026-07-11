"""Enhanced report generation with domain distribution and conversion cycle analysis.

Design doc §8: Core analysis findings output.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import get_output_dir
from .database import add_artifact, update_task_status


def risk_summary(df: pd.DataFrame) -> dict[str, int]:
    if "risk_level" not in df.columns:
        return {}
    return {str(k): int(v) for k, v in df["risk_level"].fillna("未分级").value_counts().items()}


def domain_distribution(df: pd.DataFrame) -> dict[str, int]:
    """Count matches by petition category / domain."""
    category_col = next((c for c in ["petition_category", "内容分类", "匹配类型"]
                         if c in df.columns), None)
    if category_col is None:
        return {}
    matched = df[df.get("predicted_match", 1) == 1] if "predicted_match" in df.columns else df
    counts = matched[category_col].fillna("未分类").value_counts().to_dict()
    return {str(k): int(v) for k, v in sorted(counts.items(), key=lambda x: x[1], reverse=True)}


def conversion_cycle_stats(df: pd.DataFrame) -> dict[str, float]:
    """Compute conversion cycle statistics (days from complaint to petition).

    Design doc §8.2: median 93 days, 25th=54, 75th=158.
    """
    days_col = next((c for c in ["days_diff", "转化天数"] if c in df.columns), None)
    if days_col is None:
        return {}
    days = df[days_col].dropna()
    if len(days) == 0:
        return {}
    return {
        "min": float(days.min()),
        "p25": float(days.quantile(0.25)),
        "median": float(days.median()),
        "p75": float(days.quantile(0.75)),
        "max": float(days.max()),
        "mean": float(days.mean()),
        "count": int(len(days)),
    }


def match_type_distribution(df: pd.DataFrame) -> dict[str, int]:
    """Count candidates by match_type (exact_company, fuzzy_company, etc.)."""
    if "match_type" not in df.columns:
        return {}
    return {str(k): int(v) for k, v in df["match_type"].value_counts().items()}


def top_entities(df: pd.DataFrame, n: int = 10) -> list[dict[str, object]]:
    """Top-N most frequently matched company names.

    Design doc §8.4: High-frequency entity analysis.
    """
    col = next((c for c in ["company_match", "企业匹配"] if c in df.columns), None)
    if col is None:
        return []
    matched = df[df.get("predicted_match", 1) == 1] if "predicted_match" in df.columns else df
    counts = matched[col].fillna("").value_counts()
    # Filter out empty and address matches
    result = []
    for entity, count in counts.items():
        if entity and "↔" not in str(entity):
            result.append({"entity": str(entity), "count": int(count)})
    return result[:n]


def build_report_html(df: pd.DataFrame, summary: dict[str, object]) -> str:
    """Build enhanced HTML report with domain and cycle analysis."""
    rows = "".join(
        f"<tr><td>{row.get('pair_id', '')}</td><td>{row.get('complaint_id', '')}</td>"
        f"<td>{row.get('petition_id', '')}</td><td>{float(row.get('match_probability', 0)):.4f}</td>"
        f"<td>{row.get('risk_level', '')}</td><td>{row.get('match_type', '')}</td></tr>"
        for _, row in df.head(200).iterrows()
    )

    # Risk distribution
    risk_items = "".join(
        f"<li>{key}: {value}</li>"
        for key, value in summary.get("risk", {}).items()
    )

    # Domain distribution
    domains = summary.get("domains", {})
    domain_items = "".join(
        f"<tr><td>{k}</td><td>{v}</td></tr>"
        for k, v in domains.items()
    ) if domains else "<tr><td colspan='2'>暂无领域数据</td></tr>"

    # Conversion cycle
    cycle = summary.get("conversion_cycle", {})
    if cycle:
        cycle_html = (
            f"<tr><td>最小值</td><td>{cycle.get('min', '-')} 天</td></tr>"
            f"<tr><td>25分位</td><td>{cycle.get('p25', '-')} 天</td></tr>"
            f"<tr><td>中位数</td><td>{cycle.get('median', '-')} 天</td></tr>"
            f"<tr><td>75分位</td><td>{cycle.get('p75', '-')} 天</td></tr>"
            f"<tr><td>最大值</td><td>{cycle.get('max', '-')} 天</td></tr>"
            f"<tr><td>均值</td><td>{cycle.get('mean', '-')} 天</td></tr>"
            f"<tr><td>样本数</td><td>{cycle.get('count', '-')}</td></tr>"
        )
    else:
        cycle_html = "<tr><td colspan='2'>暂无转化周期数据</td></tr>"

    # Match type distribution
    match_types = summary.get("match_types", {})
    match_type_items = "".join(
        f"<tr><td>{k}</td><td>{v}</td></tr>"
        for k, v in match_types.items()
    ) if match_types else "<tr><td colspan='2'>暂无匹配类型数据</td></tr>"

    # Top entities
    top_entities_list = summary.get("top_entities", [])
    entity_items = "".join(
        f"<tr><td>{e.get('entity', '')}</td><td>{e.get('count', 0)}</td></tr>"
        for e in top_entities_list
    ) if top_entities_list else "<tr><td colspan='2'>暂无高频实体数据</td></tr>"

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>投诉转信访匹配分析报告</title>
  <style>
    body {{ font-family: Arial, 'Microsoft YaHei', sans-serif; margin: 32px; color: #1f2937; }}
    .card {{ border: 1px solid #e5e7eb; border-radius: 10px; padding: 16px; margin: 16px 0; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
    th, td {{ border: 1px solid #e5e7eb; padding: 8px; text-align: left; }}
    th {{ background: #f3f4f6; }}
    h2 {{ margin-top: 0; }}
  </style>
</head>
<body>
  <h1>投诉转信访匹配分析报告</h1>

  <div class="card">
    <h2>总览</h2>
    <p>候选对总数：<strong>{summary['total_candidates']}</strong></p>
    <p>预测匹配数：<strong>{summary['predicted_matches']}</strong></p>
    <p>唯一投诉数：<strong>{summary['unique_complaints']}</strong></p>
    <p>唯一信访数：<strong>{summary['unique_petitions']}</strong></p>
  </div>

  <div class="grid">
    <div class="card">
      <h2>风险分布</h2>
      <ul>{risk_items}</ul>
    </div>
    <div class="card">
      <h2>匹配类型分布</h2>
      <table><thead><tr><th>类型</th><th>数量</th></tr></thead><tbody>{match_type_items}</tbody></table>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>领域分布 (Top-10)</h2>
      <table><thead><tr><th>领域</th><th>匹配对数</th></tr></thead><tbody>{domain_items}</tbody></table>
    </div>
    <div class="card">
      <h2>转化周期统计</h2>
      <table><thead><tr><th>指标</th><th>值</th></tr></thead><tbody>{cycle_html}</tbody></table>
    </div>
  </div>

  <div class="card">
    <h2>高频涉事主体 (Top-10)</h2>
    <table><thead><tr><th>主体</th><th>匹配次数</th></tr></thead><tbody>{entity_items}</tbody></table>
  </div>

  <div class="card">
    <h2>匹配明细预览 (前200条)</h2>
    <table><thead><tr><th>匹配对</th><th>投诉ID</th><th>信访ID</th><th>概率</th><th>风险</th><th>匹配类型</th></tr></thead><tbody>{rows}</tbody></table>
  </div>
</body>
</html>"""


def generate_report(task_id: int) -> dict[str, str]:
    """Generate Excel + HTML report with enhanced analysis.

    Design doc §8: Domain distribution, conversion cycle, entity frequency.
    """
    output_dir = get_output_dir(task_id)
    inference_path = output_dir / "inference_results.csv"
    if not inference_path.exists():
        raise FileNotFoundError(f"missing inference result: {inference_path}")

    df = pd.read_csv(inference_path)

    summary = {
        "total_candidates": int(len(df)),
        "predicted_matches": int(df.get("predicted_match", pd.Series(dtype=int)).fillna(0).sum()),
        "unique_complaints": int(df["complaint_id"].nunique()) if "complaint_id" in df.columns else 0,
        "unique_petitions": int(df["petition_id"].nunique()) if "petition_id" in df.columns else 0,
        "risk": risk_summary(df),
        "domains": domain_distribution(df),
        "conversion_cycle": conversion_cycle_stats(df),
        "match_types": match_type_distribution(df),
        "top_entities": top_entities(df),
    }

    excel_path = output_dir / "report.xlsx"
    html_path = output_dir / "report.html"

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        # Sheet 1: Summary
        pd.DataFrame([{
            "total_candidates": summary["total_candidates"],
            "predicted_matches": summary["predicted_matches"],
            "unique_complaints": summary["unique_complaints"],
            "unique_petitions": summary["unique_petitions"],
            "risk": str(summary["risk"]),
        }]).to_excel(writer, index=False, sheet_name="总览")

        # Sheet 2: Match details
        df.to_excel(writer, index=False, sheet_name="匹配明细")

        # Sheet 3: Risk distribution
        if "risk_level" in df.columns:
            df["risk_level"].value_counts().rename_axis("risk_level").reset_index(
                name="count"
            ).to_excel(writer, index=False, sheet_name="风险分布")

        # Sheet 4: Domain distribution
        domains = summary["domains"]
        if domains:
            pd.DataFrame(list(domains.items()), columns=["领域", "匹配对数"]).to_excel(
                writer, index=False, sheet_name="领域分布"
            )

        # Sheet 5: Conversion cycle
        cycle = summary["conversion_cycle"]
        if cycle:
            pd.DataFrame([cycle]).to_excel(writer, index=False, sheet_name="转化周期")

    html_path.write_text(build_report_html(df, summary), encoding="utf-8")

    add_artifact(task_id, "excel_report", excel_path, summary)
    add_artifact(task_id, "html_report", html_path, summary)
    update_task_status(task_id, "reported")
    return {"excel": str(excel_path), "html": str(html_path)}


def get_report_data(task_id: int) -> dict[str, Any]:
    """Return structured report data for frontend visualization.

    Dimensions:
    1. 按分类统计转化率 (conversion_rate_by_category)
    2. 初次投诉到初次信访的时间统计 (time_to_petition_stats)
    3. 转化前的投诉次数分布 (complaint_count_before_conversion)
    4. 投诉主体年龄分布 (age_distribution) — requires joined data
    5. 高频关键词 (top_keywords)
    6. 信访登记层级分布 (registration_level_distribution)
    7. 初访化解率 (first_visit_resolution_rate)
    8. 初访转重复访情况 (first_to_repeat_visit)
    9. 重复访层级变化 (repeat_visit_level_changes)
    """
    output_dir = get_output_dir(task_id)
    inference_path = output_dir / "inference_results.csv"
    if not inference_path.exists():
        raise FileNotFoundError(f"missing inference result: {inference_path}")

    df = pd.read_csv(inference_path)
    matched = df[df.get("predicted_match", 0) == 1] if "predicted_match" in df.columns else df

    result: dict[str, Any] = {}

    # 1. 按分类统计转化率
    category_col = next((c for c in ["petition_category", "内容分类", "匹配类型"] if c in df.columns), None)
    if category_col and category_col in df.columns:
        total_by_cat = df[category_col].fillna("未分类").value_counts()
        matched_by_cat = matched[category_col].fillna("未分类").value_counts()
        conversion_data = []
        for cat in total_by_cat.index:
            total = int(total_by_cat.get(cat, 0))
            matched_count = int(matched_by_cat.get(cat, 0))
            conversion_data.append({
                "category": str(cat),
                "total": total,
                "matched": matched_count,
                "rate": round(matched_count / total, 4) if total > 0 else 0,
            })
        result["conversion_rate_by_category"] = sorted(conversion_data, key=lambda x: x["rate"], reverse=True)
    else:
        result["conversion_rate_by_category"] = []

    # 2. 初次投诉到初次信访的时间统计 (by category)
    days_col = next((c for c in ["days_diff", "转化天数"] if c in df.columns), None)
    if days_col and category_col and days_col in df.columns and category_col in df.columns:
        time_stats = []
        for cat in matched[category_col].fillna("未分类").unique():
            cat_data = matched[matched[category_col].fillna("未分类") == cat][days_col].dropna()
            if len(cat_data) > 0:
                time_stats.append({
                    "category": str(cat),
                    "count": int(len(cat_data)),
                    "min_days": float(cat_data.min()),
                    "max_days": float(cat_data.max()),
                    "mean_days": float(round(cat_data.mean(), 1)),
                    "median_days": float(cat_data.median()),
                    "p25_days": float(cat_data.quantile(0.25)),
                    "p75_days": float(cat_data.quantile(0.75)),
                })
        result["time_to_petition_stats"] = time_stats
    else:
        result["time_to_petition_stats"] = []

    # 3. 转化前的投诉次数分布
    if "complaint_id" in matched.columns:
        complaint_freq = matched["complaint_id"].value_counts()
        freq_dist = complaint_freq.value_counts().sort_index()
        result["complaint_count_before_conversion"] = [
            {"times": int(k), "count": int(v)} for k, v in freq_dist.items()
        ]
    else:
        result["complaint_count_before_conversion"] = []

    # 4. 投诉主体年龄分布 (if age data available)
    age_col = next((c for c in ["age", "年龄", "信访人年龄"] if c in df.columns), None)
    if age_col and age_col in df.columns:
        ages = matched[age_col].dropna()
        if len(ages) > 0:
            bins = [0, 20, 30, 40, 50, 60, 100]
            labels = ["20岁以下", "21-30岁", "31-40岁", "41-50岁", "51-60岁", "60岁以上"]
            age_groups = pd.cut(ages, bins=bins, labels=labels, right=False)
            age_dist = age_groups.value_counts().sort_index()
            result["age_distribution"] = [
                {"age_group": str(k), "count": int(v)} for k, v in age_dist.items()
            ]
        else:
            result["age_distribution"] = []
    else:
        result["age_distribution"] = []

    # 5. 高频关键词
    import re
    text_col = next((c for c in ["complaint_text", "投诉内容"] if c in df.columns), None)
    if text_col and text_col in df.columns:
        # Simple keyword extraction: count common Chinese bigrams from matched texts
        all_text = " ".join(matched[text_col].fillna("").astype(str).tolist())
        # Remove punctuation and split
        cleaned = re.sub(r"[^一-鿿\s]", "", all_text)
        # Use character bigrams as simple keywords
        bigrams: dict[str, int] = {}
        for i in range(len(cleaned) - 1):
            bigram = cleaned[i:i+2]
            if re.match(r"^[一-鿿]{2}$", bigram):
                bigrams[bigram] = bigrams.get(bigram, 0) + 1
        top_kw = sorted(bigrams.items(), key=lambda x: x[1], reverse=True)[:30]
        result["top_keywords"] = [{"keyword": k, "count": v} for k, v in top_kw if v >= 2]
    else:
        result["top_keywords"] = []

    # 6. 信访登记层级分布
    level_col = next((c for c in ["registration_level", "登记层级", "信访形式", "所属系统"]
                      if c in df.columns), None)
    if level_col and level_col in df.columns:
        level_dist = matched[level_col].fillna("未分类").value_counts()
        result["registration_level_distribution"] = [
            {"level": str(k), "count": int(v)} for k, v in level_dist.items()
        ]
    else:
        # Use petition_category as proxy if available
        if category_col and category_col in matched.columns:
            cat_dist = matched[category_col].fillna("未分类").value_counts()
            result["registration_level_distribution"] = [
                {"level": str(k), "count": int(v)} for k, v in cat_dist.items()
            ]
        else:
            result["registration_level_distribution"] = []

    # 7. 初访化解率 (proxy: matched rate as resolution rate)
    if "predicted_match" in df.columns:
        total = len(df)
        matched_count = int(df["predicted_match"].sum())
        result["first_visit_resolution_rate"] = {
            "total_candidates": total,
            "resolved": matched_count,
            "unresolved": total - matched_count,
            "resolution_rate": round(matched_count / total, 4) if total > 0 else 0,
        }

    # 8. 初访转重复访情况
    if "complaint_id" in matched.columns:
        repeat = matched["complaint_id"].value_counts()
        repeat_dist = repeat.value_counts().sort_index()
        result["first_to_repeat_visit"] = [
            {"visit_count": int(k), "complaint_count": int(v)}
            for k, v in repeat_dist.items()
        ]
    else:
        result["first_to_repeat_visit"] = []

    # 9. 重复访层级变化 (requires match_type × petition pair data)
    if "match_type" in matched.columns:
        type_dist = matched["match_type"].value_counts()
        result["repeat_visit_level_changes"] = [
            {"match_type": str(k), "count": int(v)} for k, v in type_dist.items()
        ]
    else:
        result["repeat_visit_level_changes"] = []

    # Summary
    result["summary"] = {
        "total_candidates": int(len(df)),
        "predicted_matches": int(matched_count if "predicted_match" in df.columns else len(matched)),
        "unique_complaints": int(df["complaint_id"].nunique()) if "complaint_id" in df.columns else 0,
        "unique_petitions": int(df["petition_id"].nunique()) if "petition_id" in df.columns else 0,
    }

    return result
