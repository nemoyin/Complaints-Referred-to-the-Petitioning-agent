"""
Shared domain classification logic for complaint-to-petition analysis.

Reads classification rules from domain_config.json, providing a single source
of truth for both the webapp and standalone CLI scripts (完整报告/).

Design doc §11: 8 standard domain types with keyword-based classification.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

# ── Config cache ──
_config: dict[str, Any] | None = None


def _load_config() -> dict[str, Any]:
    global _config
    if _config is None:
        config_path = Path(__file__).parent / "domain_config.json"
        _config = json.loads(config_path.read_text(encoding="utf-8"))
    return _config


def get_domain_config() -> dict[str, Any]:
    """Return the full domain configuration as a dict."""
    return _load_config()


def get_domain_list() -> list[str]:
    """Return ordered list of domain names."""
    cfg = _load_config()
    domains = sorted(cfg["domains"].items(), key=lambda x: x[1]["order"])
    return [name for name, _ in domains]


def get_domain_order() -> dict[str, int]:
    """Return {domain_name: sort_order} mapping."""
    cfg = _load_config()
    return {name: info["order"] for name, info in cfg["domains"].items()}


def classify_domain(petition_category: str) -> str:
    """Classify a petition category string into one of 8 standard domains.

    Uses keyword matching in priority order (more specific keywords first).
    Falls back to '其他' if no keywords match.

    Args:
        petition_category: The raw petition category string
            (e.g., '城乡建设_住房保障与房地产_房地产开发管理')

    Returns:
        Standard domain label (e.g., '房地产市场')
    """
    if not petition_category or not isinstance(petition_category, str):
        return "其他"

    cfg = _load_config()
    domains_sorted = sorted(cfg["domains"].items(), key=lambda x: x[1]["order"])

    for domain_name, domain_info in domains_sorted:
        keywords = domain_info.get("keywords", [])
        if not keywords:
            continue  # skip "其他" — it's the fallback
        for kw in keywords:
            if kw in petition_category:
                return domain_name

    return "其他"


def classify_level(registration_unit: str) -> str:
    """Classify registration unit into hierarchy level.

    Args:
        registration_unit: The registration unit string
            (e.g., '四川省成都市锦江区信访局')

    Returns:
        One of: '国家级', '省级', '市级', '区级', '其他'
    """
    if not registration_unit or not isinstance(registration_unit, str):
        return "其他"

    text = str(registration_unit).strip()

    # Check in priority order: 国家级 first, then 区/县级 (before 市 to handle
    # cases like "成都市锦江区信访局" which is district-level),
    # then 市级, then 省级
    if "国家" in text or "中央" in text:
        return "国家级"
    if "区" in text or "县" in text:
        return "区级"
    if "市" in text:
        return "市级"
    if "省" in text:
        return "省级"

    return "其他"


def classify_level_from_title(title: str) -> str:
    """Classify registration level from petition title bracket prefix.

    Args:
        title: Petition title like '[市平台网上信访-求决] 关于XX的信访'

    Returns:
        One of: '国家级', '省级', '市级', '区级', '其他'
    """
    if not title or not isinstance(title, str):
        return "其他"

    if "国家" in title:
        return "国家级"
    if "省平台" in title or "省长" in title or "省领导" in title or "省信访" in title:
        return "省级"
    if "市平台" in title or "市长" in title or "市委书记" in title or "局长" in title \
            or "书记信箱" in title or "局长信箱" in title:
        return "市级"
    if "向区" in title or "区平台" in title or "区委" in title:
        return "区级"

    return "其他"


def bin_days_diff(days: pd.Series) -> pd.Series:
    """Bin days_diff values using configured time bins.

    Returns:
        Categorical Series with labels from config.
    """
    cfg = _load_config()
    tb = cfg["time_bins"]
    return pd.cut(
        days,
        bins=tb["limits"],
        labels=tb["labels"],
        right=True,
    )


def bin_ages(ages: pd.Series) -> pd.Series:
    """Bin age values using configured age bins.

    Returns:
        Categorical Series with labels from config.
        NaN values are mapped to '年龄未知'.
    """
    cfg = _load_config()
    ab = cfg["age_bins"]
    result = pd.cut(
        ages,
        bins=ab["limits"],
        labels=ab["labels"],
        right=False,
    )
    # Add '年龄未知' category for NaN
    result = result.cat.add_categories(["年龄未知"])
    result = result.fillna("年龄未知")
    return result


def bin_complaint_counts(counts: pd.Series) -> pd.Series:
    """Bin complaint count values using configured bins.

    Returns:
        Categorical Series with labels from config.
    """
    cfg = _load_config()
    cb = cfg["complaint_count_bins"]
    return pd.cut(
        counts,
        bins=cb["limits"],
        labels=cb["labels"],
        right=True,
    )


def bin_repeat_visits(counts: pd.Series) -> pd.Series:
    """Bin repeat visit count values using configured bins.

    Returns:
        Categorical Series with labels from config.
    """
    cfg = _load_config()
    rb = cfg["repeat_visit_bins"]
    return pd.cut(
        counts,
        bins=rb["limits"],
        labels=rb["labels"],
        right=True,
    )


def extract_domain_keywords(
    domain: str,
    texts: pd.Series,
    top_n: int = 10,
) -> list[dict[str, object]]:
    """Extract top-N keywords for a domain's complaint texts using jieba.

    Args:
        domain: Domain label (used for display only).
        texts: Series of complaint texts for this domain.
        top_n: Number of top keywords to return.

    Returns:
        List of {"keyword": str, "count": int} sorted descending.
    """
    if texts.empty:
        return []

    try:
        import jieba
    except ImportError:
        # Fallback: character bigrams
        return _extract_char_bigrams(texts, top_n)

    # Common stopwords
    stopwords = {
        "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
        "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着",
        "没有", "看", "好", "自己", "这", "他", "她", "它", "们", "那", "些",
        "所", "为", "所以", "因为", "但是", "然而", "虽然", "可以", "这个",
        "那个", "怎么", "什么", "哪", "吗", "啊", "哦", "呢", "吧", "被",
        "把", "从", "让", "对", "与", "及", "或", "向", "已", "已经",
        "将", "能", "能够", "可能", "应该", "需要", "希望", "要求", "反映",
        "投诉", "问题", "情况", "处理", "解决", "部门", "单位", "公司",
        "进行", "相关", "有关", "规定", "根据", "按照", "属于", "存在",
        "是否", "没有", "未", "无", "不", "不是", "非常", "比较",
        "一个", "一种", "这个", "那个", "这些", "那些", "什么", "怎么",
        "多少", "几", "多", "少", "大", "小", "高", "低", "长", "短",
        "前", "后", "左", "右", "上", "下", "中", "里", "外", "内",
        "来", "去", "出", "进", "到", "过", "回", "开", "关",
    }

    all_text = " ".join(texts.fillna("").astype(str).tolist())
    words = jieba.lcut(all_text)
    word_counts: dict[str, int] = {}
    for w in words:
        w = w.strip()
        if len(w) < 2 or w in stopwords or w.isdigit():
            continue
        word_counts[w] = word_counts.get(w, 0) + 1

    sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
    return [{"keyword": w, "count": c} for w, c in sorted_words[:top_n]]


def _extract_char_bigrams(texts: pd.Series, top_n: int = 10) -> list[dict[str, object]]:
    """Fallback keyword extraction: Chinese character bigrams."""
    all_text = "".join(texts.fillna("").astype(str).tolist())
    cleaned = re.sub(r"[^一-鿿]", "", all_text)
    bigrams: dict[str, int] = {}
    for i in range(len(cleaned) - 1):
        bg = cleaned[i:i + 2]
        if re.match(r"^[一-鿿]{2}$", bg):
            bigrams[bg] = bigrams.get(bg, 0) + 1
    sorted_bg = sorted(bigrams.items(), key=lambda x: x[1], reverse=True)
    return [{"keyword": k, "count": v} for k, v in sorted_bg[:top_n] if v >= 2]


def extract_age_from_birthday(birthday: object, reference_year: int | None = None) -> float | None:
    """Extract age from birthday field.

    Args:
        birthday: datetime or string like '1990-05-15'.
        reference_year: Year to calculate age against. Defaults to current year.

    Returns:
        Age in years, or None if unparseable.
    """
    if birthday is None or (isinstance(birthday, float) and pd.isna(birthday)):
        return None

    try:
        dt = pd.to_datetime(birthday, errors="coerce")
        if pd.isna(dt):
            return None
        ref = reference_year if reference_year else pd.Timestamp.now().year
        return float(ref - dt.year)
    except Exception:
        return None


def extract_age_from_id_card(id_number: str, reference_year: int | None = None) -> float | None:
    """Extract age from 18-digit Chinese ID card number.

    ID card positions 7-14 contain YYYYMMDD of birth.

    Args:
        id_number: 18-digit ID card number.
        reference_year: Year to calculate age against. Defaults to current year.

    Returns:
        Age in years, or None if unparseable.
    """
    if not id_number or not isinstance(id_number, str):
        return None

    id_str = str(id_number).strip()
    if len(id_str) < 14:
        return None

    try:
        birth_str = id_str[6:14]
        birth_year = int(birth_str[:4])
        ref = reference_year if reference_year else pd.Timestamp.now().year
        return float(ref - birth_year)
    except (ValueError, IndexError):
        return None
