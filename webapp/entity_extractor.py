"""
Entity extraction module for complaint-to-petition matching.

Extracts company names, addresses, and demand paragraphs from complaint/petition
text using the regex patterns defined in the matching algorithm design doc.

Design ref: 投诉转信访匹配算法设计文档.md, Section 4.1
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz

# ============================================================
# Company name extraction patterns (from design doc §4.1)
# Non-greedy with length limits to avoid over-matching.
# ============================================================
COMPANY_PATTERNS = [
    # 企业（5类标准后缀）
    r'[一-鿿（）()\d]{2,30}?(?:集团有限公司|集团股份有限公司|股份有限公司|有限责任公司|有限公司)',
    r'[一-鿿（）()\d]{2,30}?(?:合伙企业|普通合伙企业|有限合伙企业|特殊普通合伙)',
    r'[一-鿿（）()\d]{2,30}?(?:个人独资企业|外资企业|全民所有制|集体所有制|联营企业|股份合作企业)',
    r'[一-鿿（）()\d]{2,20}?律师事务所',
    r'[一-鿿（）()\d]{2,30}?农民专业(?:合作)?社(?:联合社)?',
    # 政府机构（含全称局/办，是有效投诉对象）
    r'[一-鿿（）()]{2,20}?(?:市场监督管理局|规划和自然资源局|住房建设和交通运输局|'
    r'人力资源和社会保障局|卫生健康局|教育局|文体旅局|公安局|城管局|税务局|信访局|司法局|'
    r'市场监管局|人社局|住建局|卫健局|文体局)',
    r'[一-鿿（）()]{2,20}?(?:街道办事处|镇人民政府|乡人民政府)',
    # 事业单位（常见投诉对象）
    r'[一-鿿（）()\d]{2,20}?(?:医院|社区卫生服务中心|学校|幼儿园)',
]

COMPANY_RE = re.compile('|'.join(COMPANY_PATTERNS))

# 仅过滤确非投诉主体的通信渠道和纯行政区名
NON_ENTITY_FILTER = re.compile(
    r'12345|市长热线|区长热线|'
    r'^成都市$|^四川省$'
)

# Address extraction patterns
ADDRESS_PATTERNS = [
    r'(?:[一-鿿]+(?:路|街|大道|巷))[\d]+号(?:[\d]+栋|[\d]+幢)?(?:[\d]+单元)?(?:[\d]+层)?(?:[\d]+号)?',
    r'[一-鿿]+区[一-鿿]+(?:镇|街道)[一-鿿]+(?:村|社区)[\d]+组',
    r'(?:四川省|成都市)?[一-鿿]+(?:区|县)[一-鿿]+(?:路|街|大道)[\d]+号',
    r'(?:四川省)?(?:成都市)?[一-鿿]+区[一-鿿]+(?:路|街|大道)?[\d]+号(?:[\d]+号楼|[\d]+栋)?(?:[\d]+层)?',
]

ADDRESS_RE = re.compile('|'.join(ADDRESS_PATTERNS))


def _clean_company_name(name: str) -> str:
    """Remove leading noise words (verbs, prepositions, punctuation) from extracted company names."""
    noise_patterns = [
        r'^[现当]对', r'^[现当]就', r'^投诉', r'^举报', r'^反映',
        r'^[涉关]于', r'^[请转交]', r'^建议', r'^要求', r'^希望',
        r'^[被为]', r'^由', r'^[在从向对跟和与]',
        r'^[一二三四五六七八九十\d]+[、，。,\.\s]*',
        r'^[的之]', r'^[：:]\s*', r'^[,，。！？；：\s]+',
    ]
    cleaned = name
    for pattern in noise_patterns:
        cleaned = re.sub(pattern, '', cleaned)
    return re.sub(r'^[，,。！？；：\s]+', '', cleaned)


def extract_companies(text: str) -> list[str]:
    """Extract all company full-names from text using the design doc regex patterns.

    Args:
        text: Complaint or petition content text.

    Returns:
        List of unique, cleaned company names found in the text.
    """
    if not text or not isinstance(text, str):
        return []
    matches = COMPANY_RE.findall(text)
    seen: set[str] = set()
    result: list[str] = []
    for m in matches:
        m = _clean_company_name(m)
        if len(m) < 6:
            continue
        if NON_ENTITY_FILTER.search(m):
            continue
        if m not in seen:
            seen.add(m)
            result.append(m)
    return result


def extract_addresses(text: str) -> list[str]:
    """Extract address information from text."""
    if not text or not isinstance(text, str):
        return []
    matches = ADDRESS_RE.findall(text)
    seen: set[str] = set()
    result: list[str] = []
    for m in matches:
        if len(m) >= 8 and m not in seen:
            seen.add(m)
            result.append(m)
    return result


def normalize_company(name: str) -> str:
    """Normalize a company name for matching.

    Removes parenthesized content (usually location), whitespace.
    """
    name = name.strip()
    name = re.sub(r'[（(].+?[）)]', '', name)
    name = re.sub(r'\s+', '', name)
    return name


def extract_demand_text(text: str) -> str:
    """Extract the demand/诉求 paragraph from complaint or petition text.

    Tries structured tags first, then keyword-based extraction,
    then falls back to the last third of the text (where demands usually appear).

    Args:
        text: Full complaint or petition content.

    Returns:
        Extracted demand text segment.
    """
    if not text or not isinstance(text, str):
        return ''

    # Try structured tags
    demand_match = re.search(r'【投诉诉求】\s*(.+?)(?:【|$)', text)
    if demand_match:
        return demand_match.group(1).strip()

    # Try keyword-based extraction
    for keyword in ['诉求', '要求', '请求']:
        match = re.search(rf'(?:{keyword})[：:]\s*(.+?)(?:\r|\n|$)', text)
        if match:
            return match.group(1).strip()

    # Fallback: return last 1/3 of text (demands are usually at the end)
    text_len = len(text)
    if text_len > 100:
        return text[text_len * 2 // 3:]

    return text


def token_sort_similarity(s1: str, s2: str) -> float:
    """Compute token-sort similarity for two strings using rapidfuzz.

    Uses rapidfuzz.token_sort_ratio for edit-distance-insensitive matching,
    ideal for Chinese company names with word-order differences.

    Args:
        s1: First string.
        s2: Second string.

    Returns:
        Similarity score in [0, 1].
    """
    if not s1 or not s2:
        return 0.0
    return fuzz.token_sort_ratio(s1, s2) / 100.0
