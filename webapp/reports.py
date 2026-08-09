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
    df = _add_domain_column(df)  # Compute domain once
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


# ============================================================
# Enhanced 9-Table Report Generation (Design doc §11)
# ============================================================

def _add_domain_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add '诉求类型' column to DataFrame using shared domain classifier."""
    if "诉求类型" in df.columns:
        return df  # Already computed
    from .domain_classifier import classify_domain

    cat_col = next((c for c in ["petition_category", "内容分类"] if c in df.columns), None)
    if cat_col:
        df = df.copy()
        df["诉求类型"] = df[cat_col].fillna("").apply(classify_domain)
    else:
        df = df.copy()
        df["诉求类型"] = "其他"
    return df


def _get_domain_order() -> dict[str, int]:
    from .domain_classifier import get_domain_order
    return get_domain_order()


def _table_1_conversion_rate(df: pd.DataFrame) -> list[dict[str, Any]]:
    """表1: 按类型统计转化率表."""
    df = _add_domain_column(df)
    domains_order = _get_domain_order()
    matched = df[df.get("predicted_match", 1) == 1] if "predicted_match" in df.columns else df

    total_by_domain = df.groupby("诉求类型").size()
    matched_by_domain = matched.groupby("诉求类型").size()
    total_all = int(total_by_domain.sum())

    rows = []
    for domain in sorted(total_by_domain.index, key=lambda d: domains_order.get(d, 99)):
        total = int(total_by_domain.get(domain, 0))
        m_count = int(matched_by_domain.get(domain, 0))
        rate = round(m_count / total, 4) if total > 0 else 0.0
        pct = round(total / total_all * 100, 1) if total_all > 0 else 0.0
        rows.append({
            "投诉类型": domain,
            "投诉事项数": total,
            "转化信访事项数": m_count,
            "转化率": f"{rate:.1%}",
            "占比": f"{pct}%",
        })
    return rows


def _table_2_time_to_petition(df: pd.DataFrame) -> list[dict[str, Any]]:
    """表2: 从初次投诉转化为初次信访的时间."""
    from .domain_classifier import bin_days_diff

    df = _add_domain_column(df)
    domains_order = _get_domain_order()
    matched = df[df.get("predicted_match", 1) == 1] if "predicted_match" in df.columns else df

    days_col = next((c for c in ["days_diff", "转化天数"] if c in df.columns), None)
    if days_col is None or days_col not in df.columns:
        return []

    time_labels = ["≤5天", "6~10天", "11~15天", "16~30天", "31~60天", "61~90天",
                   "91~180天", "181~360天", ">360天"]

    rows = []
    for domain in sorted(matched["诉求类型"].unique(), key=lambda d: domains_order.get(d, 99)):
        domain_data = matched[matched["诉求类型"] == domain]
        days = domain_data[days_col].dropna()
        if len(days) == 0:
            continue

        binned = bin_days_diff(days)
        counts = binned.value_counts()

        row: dict[str, Any] = {
            "诉求类型": domain,
            "转化信访事项数": int(len(days)),
            "转化天数中位数": round(float(days.median()), 1),
        }
        for label in time_labels:
            row[label] = int(counts.get(label, 0))
        rows.append(row)
    return rows


def _table_3_complaint_counts(df: pd.DataFrame) -> list[dict[str, Any]]:
    """表3: 转化为初次信访前的投诉次数.

    Counts how many petitions each complaint is matched to, grouped by domain.
    This reflects "one complaint → N petitions (repeat escalation)".
    Also uses petition_name to count same-person complaint frequency when available.
    """
    from .domain_classifier import bin_complaint_counts

    df = _add_domain_column(df)
    domains_order = _get_domain_order()
    matched = df[df.get("predicted_match", 1) == 1] if "predicted_match" in df.columns else df

    if "complaint_id" not in matched.columns or "petition_id" not in matched.columns:
        return []

    # Count petitions per complaint (complaint→petition cardinality)
    freq = matched.groupby(["诉求类型", "complaint_id"])["petition_id"].nunique().reset_index()
    freq.columns = ["诉求类型", "complaint_id", "投诉次数"]

    count_labels = ["1次", "2~5次", "6~10次", "11~15次", "16~20次",
                    "21~30次", "31~40次", "41~50次", "50次以上"]

    rows = []
    for domain in sorted(freq["诉求类型"].unique(), key=lambda d: domains_order.get(d, 99)):
        domain_data = freq[freq["诉求类型"] == domain]
        counts = domain_data["投诉次数"]
        binned = bin_complaint_counts(counts)
        dist = binned.value_counts()

        row: dict[str, Any] = {
            "诉求类型": domain,
            "转化信访事项数": int(len(counts)),
            "平均投诉次数": round(float(counts.mean()), 1),
        }
        for label in count_labels:
            row[label] = int(dist.get(label, 0))
        rows.append(row)
    return rows


def _table_4_age_distribution(df: pd.DataFrame, task_id: int | None = None) -> list[dict[str, Any]]:
    """表4: 转化为信访的投诉主体年龄分布."""
    from .domain_classifier import bin_ages, extract_age_from_birthday, extract_age_from_id_card

    df = _add_domain_column(df)
    domains_order = _get_domain_order()
    matched = df[df.get("predicted_match", 1) == 1] if "predicted_match" in df.columns else df

    age_labels = ["17岁以下", "18-30岁", "31-40岁", "41-50岁", "51-60岁", "61-70岁", "71岁以上"]

    age_col = next((c for c in ["age", "年龄", "信访人年龄"] if c in matched.columns), None)
    birthday_col = next((c for c in ["birthday", "生日"] if c in matched.columns), None)
    id_col = next((c for c in ["id_number", "信访人证件号码"] if c in matched.columns), None)

    ages = pd.Series([None] * len(matched), dtype=float, index=matched.index)
    if age_col and age_col in matched.columns:
        ages = pd.to_numeric(matched[age_col], errors="coerce")
    else:
        # Use birthday first, fall back to id_number for NaN values
        if birthday_col and birthday_col in matched.columns:
            from_birthday = matched[birthday_col].apply(lambda x: extract_age_from_birthday(x))
            ages = ages.fillna(pd.to_numeric(from_birthday, errors="coerce"))
        if id_col and id_col in matched.columns:
            from_id = matched[id_col].apply(lambda x: extract_age_from_id_card(x))
            ages = ages.fillna(pd.to_numeric(from_id, errors="coerce"))

    binned = bin_ages(ages)

    rows = []
    for domain in sorted(matched["诉求类型"].unique(), key=lambda d: domains_order.get(d, 99)):
        domain_mask = matched["诉求类型"] == domain
        domain_ages = ages[domain_mask].dropna()
        domain_binned = binned[domain_mask]

        row: dict[str, Any] = {
            "诉求类型": domain,
            "转化信访事项数": int(domain_mask.sum()),
            "平均年龄": round(float(domain_ages.mean()), 1) if len(domain_ages) > 0 else "未知",
        }
        for label in age_labels:
            row[label] = int((domain_binned == label).sum())
        row["年龄未知"] = int((domain_binned == "年龄未知").sum() + domain_binned.isna().sum())
        rows.append(row)
    return rows


def _table_5_top_keywords(df: pd.DataFrame) -> list[dict[str, Any]]:
    """表5: 按类型统计高频词."""
    from .domain_classifier import extract_domain_keywords

    df = _add_domain_column(df)
    domains_order = _get_domain_order()
    matched = df[df.get("predicted_match", 1) == 1] if "predicted_match" in df.columns else df

    text_col = next((c for c in ["complaint_text", "投诉内容"] if c in matched.columns), None)
    if text_col is None:
        return []

    rows = []
    for domain in sorted(matched["诉求类型"].unique(), key=lambda d: domains_order.get(d, 99)):
        domain_texts = matched[matched["诉求类型"] == domain][text_col]
        keywords = extract_domain_keywords(domain, domain_texts, top_n=10)
        kw_str = "、".join([kw["keyword"] for kw in keywords[:10]]) if keywords else "暂无"
        rows.append({"诉求类型": domain, "高频词": kw_str})
    return rows


def _table_6_registration_level(df: pd.DataFrame) -> list[dict[str, Any]]:
    """表6: 按类型统计初次登记层级."""
    from .domain_classifier import classify_level_from_title, classify_level

    df = _add_domain_column(df)
    domains_order = _get_domain_order()
    matched = df[df.get("predicted_match", 1) == 1] if "predicted_match" in df.columns else df

    title_col = next((c for c in ["petition_title", "标题"] if c in matched.columns), None)
    unit_col = next((c for c in ["registration_unit", "登记单位"] if c in matched.columns), None)

    if title_col and title_col in matched.columns:
        levels = matched[title_col].fillna("").apply(classify_level_from_title)
    elif unit_col and unit_col in matched.columns:
        levels = matched[unit_col].fillna("").apply(classify_level)
    else:
        return []

    level_names = ["国家级", "省级", "市级", "区级"]

    rows = []
    for domain in sorted(matched["诉求类型"].unique(), key=lambda d: domains_order.get(d, 99)):
        domain_mask = matched["诉求类型"] == domain
        domain_levels = levels[domain_mask]
        dist = domain_levels.value_counts()

        row: dict[str, Any] = {
            "诉求类型": domain,
            "转化信访事项数": int(domain_mask.sum()),
        }
        for level in level_names:
            row[level] = int(dist.get(level, 0))
        rows.append(row)
    return rows


def _table_7_resolution_rate(df: pd.DataFrame) -> list[dict[str, Any]]:
    """表7: 按类型统计初访化解率."""
    df = _add_domain_column(df)
    domains_order = _get_domain_order()
    matched = df[df.get("predicted_match", 1) == 1] if "predicted_match" in df.columns else df

    att_col = next((c for c in ["complaint_satisfaction_attitude", "态度满意情况"] if c in df.columns), None)
    res_col = next((c for c in ["complaint_satisfaction_result", "结果满意情况"] if c in df.columns), None)

    rows = []
    for domain in sorted(matched["诉求类型"].unique(), key=lambda d: domains_order.get(d, 99)):
        domain_data = matched[matched["诉求类型"] == domain]
        total = int(len(domain_data))

        if att_col and res_col and att_col in domain_data.columns and res_col in domain_data.columns:
            # Exact match on "满意" to avoid matching "不满意"
            resolved_mask = (domain_data[att_col].fillna("") == "满意") & \
                            (domain_data[res_col].fillna("") == "满意")
            resolved = int(resolved_mask.sum())
            rate_str = f"{resolved/total:.1%}" if total > 0 else "0%"
        else:
            resolved = 0
            rate_str = "数据缺失"

        rows.append({
            "诉求类型": domain,
            "转化信访事项数": total,
            "一次性化解件数": resolved,
            "一次性化解率": rate_str,
        })
    return rows


def _table_8_repeat_visits(df: pd.DataFrame) -> list[dict[str, Any]]:
    """表8: 按类型统计初访转重复访."""
    from .domain_classifier import bin_repeat_visits

    df = _add_domain_column(df)
    domains_order = _get_domain_order()
    matched = df[df.get("predicted_match", 1) == 1] if "predicted_match" in df.columns else df

    if "complaint_id" not in matched.columns:
        return []

    repeat_freq = matched.groupby(["诉求类型", "complaint_id"]).size().reset_index()
    repeat_freq.columns = ["诉求类型", "complaint_id", "重复次数"]

    repeat_labels = ["重复1次", "重复2次", "重复3次", "重复4次", "重复5次", "重复6次",
                     "重复7次", "重复8次", "重复9次", "重复10次", "重复11次", "11次以上"]

    rows = []
    for domain in sorted(repeat_freq["诉求类型"].unique(), key=lambda d: domains_order.get(d, 99)):
        domain_data = repeat_freq[repeat_freq["诉求类型"] == domain]
        counts = domain_data["重复次数"]
        repeat_data = counts[counts > 1]
        binned = bin_repeat_visits(repeat_data) if len(repeat_data) > 0 else pd.Series(dtype=int)
        dist = binned.value_counts() if len(binned) > 0 else pd.Series(dtype=int)

        row: dict[str, Any] = {
            "诉求类型": domain,
            "重复访事项数": int(len(repeat_data)),
        }
        for label in repeat_labels:
            row[label] = int(dist.get(label, 0))
        rows.append(row)
    return rows


def _table_9_repeat_level_changes(df: pd.DataFrame) -> list[dict[str, Any]]:
    """表9: 按类型统计重复访登记层级变化."""
    from .domain_classifier import classify_level_from_title, classify_level

    df = _add_domain_column(df)
    domains_order = _get_domain_order()
    matched = df[df.get("predicted_match", 1) == 1] if "predicted_match" in df.columns else df

    title_col = next((c for c in ["petition_title", "标题"] if c in matched.columns), None)
    unit_col = next((c for c in ["registration_unit", "登记单位"] if c in matched.columns), None)

    if title_col and title_col in matched.columns:
        levels = matched[title_col].fillna("").apply(classify_level_from_title)
    elif unit_col and unit_col in matched.columns:
        levels = matched[unit_col].fillna("").apply(classify_level)
    else:
        return []

    flow_data: dict[str, list[tuple[str, str]]] = {}
    for (domain, cid), group in matched.groupby(["诉求类型", "complaint_id"]):
        if len(group) < 2:
            continue
        idx_list = list(group.index)
        first_level = levels.loc[idx_list[0]]
        last_level = levels.loc[idx_list[-1]]
        flow_data.setdefault(domain, []).append((first_level, last_level))

    flow_transitions = ["区→市", "区→省", "区→国家", "市→省", "市→国家", "省→国家"]
    same_levels = ["均在区级", "均在市级", "均在省级", "均在国家级"]

    rows = []
    for domain in sorted(flow_data.keys(), key=lambda d: domains_order.get(d, 99)):
        flows = flow_data[domain]
        same_count = 0
        up_count = 0
        same_detail: dict[str, int] = {s: 0 for s in same_levels}
        flow_detail: dict[str, int] = {t: 0 for t in flow_transitions}

        for first, last in flows:
            if first == last:
                same_count += 1
                key = f"均在{first}级"
                if key in same_detail:
                    same_detail[key] += 1
            else:
                up_count += 1
                trans_map = {
                    "区→市": "区→市", "区→省": "区→省", "区→国": "区→国家",
                    "市→省": "市→省", "市→国": "市→国家", "省→国": "省→国家",
                }
                short = f"{first[0]}→{last[0]}"
                mapped = trans_map.get(short, "")
                if mapped in flow_detail:
                    flow_detail[mapped] += 1

        row: dict[str, Any] = {
            "诉求类型": domain,
            "重复访事项数": len(flows),
            "同层级合计": same_count,
        }
        for s in same_levels:
            row[s] = same_detail.get(s, 0)
        row["向上流动合计"] = up_count
        for t in flow_transitions:
            row[t] = flow_detail.get(t, 0)
        rows.append(row)
    return rows


def get_enhanced_report_data(task_id: int) -> dict[str, Any]:
    """Generate enhanced 9-table report data from inference results."""
    output_dir = get_output_dir(task_id)
    inference_path = output_dir / "inference_results.csv"
    if not inference_path.exists():
        raise FileNotFoundError(f"missing inference result: {inference_path}")

    df = pd.read_csv(inference_path)
    df = _add_domain_column(df)  # Compute domain once
    matched = df[df.get("predicted_match", 0) == 1] if "predicted_match" in df.columns else df

    return {
        "summary": {
            "total_candidates": int(len(df)),
            "predicted_matches": int(matched["predicted_match"].sum()) if "predicted_match" in df.columns else len(matched),
            "unique_complaints": int(df["complaint_id"].nunique()) if "complaint_id" in df.columns else 0,
            "unique_petitions": int(df["petition_id"].nunique()) if "petition_id" in df.columns else 0,
        },
        "conversion_rate": _table_1_conversion_rate(df),
        "time_to_petition": _table_2_time_to_petition(df),
        "complaint_counts": _table_3_complaint_counts(df),
        "age_distribution": _table_4_age_distribution(df, task_id),
        "top_keywords": _table_5_top_keywords(df),
        "registration_level": _table_6_registration_level(df),
        "resolution_rate": _table_7_resolution_rate(df),
        "repeat_visits": _table_8_repeat_visits(df),
        "repeat_level_changes": _table_9_repeat_level_changes(df),
    }


def generate_enhanced_report(
    task_id: int,
    threshold: float = 0.5,
    pair_ids: list[str] | None = None,
    progress_callback: bool = True,
) -> dict[str, Any]:
    """Generate enhanced 9-table Excel report with progress tracking."""
    from .progress import (
        init_report_progress, set_report_step, add_report_log,
        set_report_done, set_report_error,
    )
    from .database import add_report_record

    output_dir = get_output_dir(task_id)
    report_dir = output_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    inference_path = output_dir / "inference_results.csv"
    if not inference_path.exists():
        raise FileNotFoundError(f"missing inference result: {inference_path}")

    df = pd.read_csv(inference_path)

    if "event_similarity" in df.columns:
        df = df[df["event_similarity"] >= threshold]
    if pair_ids:
        df = df[df["pair_id"].isin(pair_ids)]

    if len(df) == 0:
        return {"status": "error", "message": "没有匹配对满足筛选条件"}

    pair_count = int(len(df))
    if progress_callback:
        init_report_progress(task_id, threshold, pair_count)

    table_funcs = [
        (1, "按类型统计转化率", _table_1_conversion_rate, "conversion_rate"),
        (2, "初次投诉→信访时间", _table_2_time_to_petition, "time_to_petition"),
        (3, "投诉次数分布", _table_3_complaint_counts, "complaint_counts"),
        (4, "年龄分布", _table_4_age_distribution, "age_distribution"),
        (5, "高频词", _table_5_top_keywords, "top_keywords"),
        (6, "初次登记层级", _table_6_registration_level, "registration_level"),
        (7, "初访化解率", _table_7_resolution_rate, "resolution_rate"),
        (8, "初访转重复访", _table_8_repeat_visits, "repeat_visits"),
        (9, "重复访层级变化", _table_9_repeat_level_changes, "repeat_level_changes"),
    ]

    report_data: dict[str, Any] = {"summary": {"filtered_pairs": pair_count}}

    try:
        for table_id, name, func, key in table_funcs:
            if progress_callback:
                set_report_step(task_id, table_id)
                add_report_log(task_id, f"正在生成: {name}...")
            report_data[key] = func(df)
            if progress_callback:
                add_report_log(task_id, f"✅ {name}完成")

        excel_path = report_dir / "enhanced_report.xlsx"
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            pd.DataFrame([report_data.get("summary", {})]).to_excel(
                writer, index=False, sheet_name="总览"
            )
            for table_id, name, func, key in table_funcs:
                data = report_data.get(key, [])
                if isinstance(data, list) and data:
                    pd.DataFrame(data).to_excel(writer, index=False, sheet_name=f"表{table_id}")

        add_report_record(
            task_id=task_id, report_type="enhanced_9table",
            filter_threshold=threshold, pair_count=pair_count,
            excel_path=str(excel_path),
            metadata={"tables_generated": len(table_funcs)},
        )

        if progress_callback:
            set_report_done(task_id)
            add_report_log(task_id, "🎉 全部9类报告生成完成！")

        return {
            "status": "ok", "task_id": task_id, "pair_count": pair_count,
            "threshold": threshold, "artifacts": {"excel": str(excel_path)},
            "report_data": report_data,
        }
    except Exception as exc:
        if progress_callback:
            set_report_error(task_id, str(exc))
        raise
