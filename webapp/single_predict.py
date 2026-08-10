"""
Single complaint prediction module.

Predicts the probability of a complaint escalating to a petition using
a heuristic model based on historical domain conversion rates and text risk analysis.

Design doc §15: Heuristic model — 0.4×domain_rate + 0.3×entity_risk + 0.3×keyword_risk.
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .domain_classifier import classify_domain, get_domain_config
from .entity_extractor import extract_companies, extract_demand_text


# ── Risk keyword lists per domain ──
DOMAIN_RISK_KEYWORDS: dict[str, list[str]] = {
    "商品与服务类消费": [
        "退费", "退款", "退货", "虚假宣传", "欺诈", "质量问题", "违约",
        "跑路", "失联", "不予处理", "推诿", "拖延", "强制消费", "霸王条款",
        "安全隐患", "过期", "变质", "三无产品", "假货", "维权",
    ],
    "工资福利": [
        "拖欠", "克扣", "不缴", "欠缴", "未签合同", "违法辞退", "不赔偿",
        "工伤", "加班费", "不发", "少发", "未足额", "未支付", "赔偿金",
        "不承认", "否认", "威胁", "强迫", "暴力",
    ],
    "房地产市场": [
        "烂尾", "延期交付", "质量问题", "产权证", "虚假宣传", "承诺不兑现",
        "挪用", "资金链", "断供", "停贷", "降价", "违约", "强拆",
        "违法建筑", "违建", "产权纠纷", "面积缩水",
    ],
    "金融服务": [
        "诈骗", "非法集资", "高利贷", "套路贷", "暴力催收", "征信",
        "盗刷", "未经授权", "未告知", "隐瞒", "误导", "诱导", "虚假宣传",
        "拒赔", "不理赔", "拖延理赔",
    ],
    "医疗服务": [
        "误诊", "漏诊", "医疗事故", "过度医疗", "乱收费", "天价",
        "态度恶劣", "拒诊", "推诿", "红包", "回扣", "假药", "过期药",
        "感染", "并发症", "后遗症", "致残", "致死",
    ],
    "建筑市场监督管理": [
        "拖欠工程款", "拖欠工资", "层层转包", "违法分包", "挂靠",
        "无资质", "偷工减料", "豆腐渣", "安全隐患", "未验收", "未备案",
        "强揽工程", "围标", "串标",
    ],
    "法律服务": [
        "乱收费", "虚假承诺", "包打赢", "泄露隐私", "利益冲突",
        "失职", "不尽责", "拖延", "推诿", "威胁", "恐吓",
    ],
    "其他": [
        "推诿", "拖延", "不作为", "乱作为", "违规", "违法",
        "腐败", "受贿", "滥用职权", "程序违法",
    ],
}


def _get_domain_history(task_id: int | None = None) -> dict[str, dict[str, float]]:
    """Load historical domain conversion rates from past task results.

    If no task history is available, returns default baseline rates.
    """
    from .config import get_data_dir

    default_rates = {
        "商品与服务类消费": {"total": 0, "matched": 0, "rate": 0.085},
        "工资福利": {"total": 0, "matched": 0, "rate": 0.152},
        "房地产市场": {"total": 0, "matched": 0, "rate": 0.118},
        "金融服务": {"total": 0, "matched": 0, "rate": 0.073},
        "医疗服务": {"total": 0, "matched": 0, "rate": 0.065},
        "建筑市场监督管理": {"total": 0, "matched": 0, "rate": 0.094},
        "法律服务": {"total": 0, "matched": 0, "rate": 0.042},
        "其他": {"total": 0, "matched": 0, "rate": 0.055},
    }

    # Try to load actual history from any completed task
    data_dir = get_data_dir()
    tasks_dir = data_dir / "tasks"
    if not tasks_dir.exists():
        return default_rates

    accumulated: dict[str, dict[str, int]] = {}
    for task_dir in sorted(tasks_dir.iterdir(), reverse=True):
        inference_path = task_dir / "outputs" / "inference_results.csv"
        if not inference_path.exists():
            continue
        try:
            df = pd.read_csv(inference_path)
            if "predicted_match" not in df.columns:
                continue
            if "petition_category" not in df.columns:
                continue
            for _, row in df.iterrows():
                cat = str(row.get("petition_category", ""))
                domain = classify_domain(cat)
                if domain not in accumulated:
                    accumulated[domain] = {"total": 0, "matched": 0}
                accumulated[domain]["total"] += 1
                if int(row.get("predicted_match", 0)) == 1:
                    accumulated[domain]["matched"] += 1
            break  # Only use the most recent task
        except Exception:
            continue

    if not accumulated:
        return default_rates

    result: dict[str, dict[str, float]] = {}
    for domain, counts in accumulated.items():
        total = counts["total"]
        matched = counts["matched"]
        result[domain] = {
            "total": float(total),
            "matched": float(matched),
            "rate": round(matched / total, 4) if total > 0 else 0.05,
        }

    # Ensure all domains are present
    for domain, default in default_rates.items():
        if domain not in result:
            result[domain] = default

    return result


def _get_model_weights(model_name: str = "") -> tuple[float, float, float]:
    """Get feature weights from an XGBoost model, or return defaults.

    Maps XGBoost feature importance (entity_similarity, demand_similarity,
    event_similarity) to heuristic weights (entity_risk, domain_rate, keyword_risk).

    Returns (w_entity, w_demand, w_event) summing to ~1.0.
    """
    if not model_name:
        return (0.30, 0.40, 0.30)  # default heuristic weights

    from .config import PROJECT_ROOT

    model_path = PROJECT_ROOT / "models" / f"{model_name}.pkl"
    if not model_path.exists():
        return (0.30, 0.40, 0.30)

    try:
        with model_path.open("rb") as f:
            model = pickle.load(f)

        # Extract feature importance
        importance = {}
        if hasattr(model, "feature_importances_"):
            from .pipeline import FEATURE_COLUMNS
            for i, col in enumerate(FEATURE_COLUMNS):
                if i < len(model.feature_importances_):
                    importance[col] = float(model.feature_importances_[i])

        if importance:
            total = sum(importance.values()) or 1.0
            w_entity = importance.get("entity_similarity", 0.3) / total
            w_demand = importance.get("demand_similarity", 0.4) / total
            w_event = importance.get("event_similarity", 0.3) / total
            # Normalize to sum to 1.0
            s = w_entity + w_demand + w_event
            if s > 0:
                return (w_entity / s, w_demand / s, w_event / s)
    except Exception:
        pass

    return (0.30, 0.40, 0.30)


def _entity_risk_score(companies: list[str]) -> float:
    """Score entity risk based on extracted company names.

    Having no identifiable company is itself a risk indicator (0.5),
    as the complaint may be about complex organizational issues.
    """
    if not companies:
        return 0.5  # No entity found — moderate risk baseline

    # Having entity info means we can track it — lower baseline risk
    return 0.3


def _keyword_risk_score(text: str, domain: str) -> float:
    """Score text risk based on high-risk keywords for the domain."""
    keywords = DOMAIN_RISK_KEYWORDS.get(domain, DOMAIN_RISK_KEYWORDS["其他"])
    if not text:
        return 0.3

    text_lower = text.lower()
    match_count = 0
    total_weight = 0.0
    for kw in keywords:
        if kw in text:
            match_count += 1
            total_weight += 1.0

    if match_count == 0:
        return 0.2
    if match_count <= 2:
        return 0.4
    if match_count <= 5:
        return 0.6
    return min(0.95, 0.6 + (match_count - 5) * 0.05)


def _text_length_factor(text: str) -> float:
    """Adjust risk based on text length (longer = more detail = more likely real issue)."""
    length = len(text or "")
    if length < 50:
        return 0.9   # Very short — less information
    if length < 200:
        return 1.0   # Normal
    if length < 1000:
        return 1.05  # Detailed
    return 1.1       # Very detailed


def predict_from_text(
    complaint_text: str,
    model_name: str = "",
    task_id: int | None = None,
) -> dict[str, Any]:
    """Predict conversion probability from a single complaint text.

    Two modes:
    - Heuristic (default): probability = w1×domain_rate + w2×entity_risk + w3×keyword_risk
    - Model-guided: loads XGBoost feature importance to derive weights,
      producing a more calibrated probability aligned with the trained model.

    Args:
        complaint_text: Raw complaint text content.
        model_name: If non-empty, loads models/{model_name}.pkl and uses its
                    feature importance to weight the heuristic factors.
        task_id: Optional task ID to use historical data from.

    Returns:
        Dict with keys: probability, risk_level, domain, companies, keywords_matched.
    """
    if not complaint_text or not complaint_text.strip():
        return {
            "probability": 0.0,
            "risk_level": "无法判定",
            "domain": "未知",
            "companies": [],
            "keywords_matched": [],
            "factors": {},
            "message": "投诉文本为空",
        }

    text = str(complaint_text).strip()

    # 1. Classify domain from text content (keyword-based)
    domain = _classify_from_text(text)
    if domain == "其他":
        # Try more specific parsing of the text
        domain = _classify_from_text_detailed(text)

    # 2. Get historical conversion rate for this domain
    domain_history = _get_domain_history(task_id)
    domain_info = domain_history.get(domain, {"rate": 0.05})
    domain_rate = float(domain_info.get("rate", 0.05))

    # 3. Extract entities
    companies = list(dict.fromkeys(extract_companies(text)))
    entity_score = _entity_risk_score(companies)

    # 4. Keyword risk analysis
    kw_score = _keyword_risk_score(text, domain)
    matched_keywords = [
        kw for kw in DOMAIN_RISK_KEYWORDS.get(domain, [])
        if kw in text
    ]

    # 5. Determine weights — from model if specified, otherwise defaults
    w_entity, w_demand, w_event = _get_model_weights(model_name)

    # 6. Length adjustment
    length_factor = _text_length_factor(text)

    # 7. Compute final probability
    raw_prob = w_demand * domain_rate + w_entity * entity_score + w_event * kw_score
    probability = min(1.0, max(0.0, raw_prob * length_factor))

    # 8. Risk level
    if probability >= 0.7:
        risk_level = "高风险"
    elif probability >= 0.3:
        risk_level = "中风险"
    else:
        risk_level = "低风险"

    model_label = f"model:{model_name}" if model_name else "heuristic_v1"
    weights_msg = ""
    if model_name:
        weights_msg = f" (模型权重: 实体{w_entity:.2f} 诉求{w_demand:.2f} 事件{w_event:.2f})"

    return {
        "probability": round(probability, 4),
        "risk_level": risk_level,
        "domain": domain,
        "companies": companies[:5],
        "keywords_matched": matched_keywords[:10],
        "factors": {
            "domain_rate": round(domain_rate, 4),
            "entity_score": round(entity_score, 4),
            "keyword_score": round(kw_score, 4),
            "length_factor": round(length_factor, 4),
            "weights": {"entity": round(w_entity, 4), "domain": round(w_demand, 4), "keyword": round(w_event, 4)},
        },
        "model_used": model_label,
        "message": (
            f"领域'{domain}'历史转化率 {domain_rate:.1%}，"
            f"实体风险 {entity_score:.2f}，"
            f"关键词风险 {kw_score:.2f}"
            + weights_msg
        ),
    }


def _classify_from_text(text: str) -> str:
    """Classify domain from raw complaint text using keyword matching.

    Uses the same keyword definitions as domain_config.json for consistency.
    """
    from .domain_classifier import get_domain_config

    cfg = get_domain_config()
    domains = cfg.get("domains", {})

    # Build keyword scores from the shared config
    domain_keywords: dict[str, list[str]] = {}
    for name, info in domains.items():
        if name == "其他":
            continue
        keywords = info.get("keywords", [])
        if keywords:
            domain_keywords[name] = keywords

    scores: dict[str, int] = {}
    for domain, keywords in domain_keywords.items():
        score = sum(1 for kw in keywords if kw in text)
        if score > 0:
            scores[domain] = score

    if scores:
        return max(scores, key=lambda k: scores[k])
    return "其他"


def _classify_from_text_detailed(text: str) -> str:
    """More detailed domain classification using demand text extraction."""
    demand = extract_demand_text(text)
    combined = text + " " + (demand or "")
    return _classify_from_text(combined)
