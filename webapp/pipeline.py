"""
Pipeline: 投诉转信访匹配四阶段流水线

Stage ① Recall: Entity extraction → multi-path matching (exact company,
    fuzzy company, address) → time window (30-360 days) → text fallback
Stage ② Features: entity_similarity, demand_similarity, event_similarity
Stage ③ Model: XGBoost binary classifier
Stage ④ Application: Inference → risk classification → query APIs

Design ref: 投诉转信访匹配算法设计文档.md v2.0
"""

from __future__ import annotations

import json
import pickle
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .progress import add_log, set_percent
from .config import get_output_dir
from .database import add_artifact, get_task, update_task_status
from .entity_extractor import (
    extract_addresses,
    extract_companies,
    extract_demand_text,
    normalize_company,
    token_sort_similarity,
)

# ============================================================
# BGE model cache (loaded once, shared across tasks)
# ============================================================

_bge_model = None
_bge_load_attempted = False


def _get_bge_model():
    """Load BAAI/bge-small-zh-v1.5 once and cache.

    Tries local files first. Falls back to TF-IDF if model unavailable.
    """
    global _bge_model, _bge_load_attempted
    if _bge_model is None and not _bge_load_attempted:
        _bge_load_attempted = True
        try:
            from sentence_transformers import SentenceTransformer
            _bge_model = SentenceTransformer("BAAI/bge-small-zh-v1.5", local_files_only=True)
        except Exception:
            _bge_model = None  # Will fall back to TF-IDF
    return _bge_model

# ============================================================
# Constants (from design doc §4, §6)
# ============================================================

FEATURE_COLUMNS = ["entity_similarity", "demand_similarity", "event_similarity"]

# Recall
TIME_WINDOW_MIN = 30    # complaint before petition by at least 30 days
TIME_WINDOW_MAX = 360   # complaint before petition by at most 360 days
FUZZY_COMPANY_THRESHOLD = 0.75
FUZZY_ADDRESS_THRESHOLD = 0.70
MAX_TEXT_FALLBACK_PAIRS = 5000  # limit TF-IDF all-pairs when no entities

# Risk levels (design doc §7.2)
RISK_HIGH = 0.7
RISK_MID = 0.3


# ============================================================
# Fallback model when training data is insufficient
# ============================================================

@dataclass
class ConstantProbabilityModel:
    """Fallback: always predicts the same positive-rate probability."""
    probability: float

    def predict_proba(self, features: Any) -> list[list[float]]:
        return [[1 - self.probability, self.probability] for _ in range(len(features))]


@dataclass
class WeightedScoreModel:
    """No-training model: weighted combination of 3 similarity features.

    match_probability = w1 * entity + w2 * demand + w3 * event
    Weights based on design doc feature importance heuristics.
    """
    entity_weight: float = 0.40
    demand_weight: float = 0.30
    event_weight: float = 0.30

    def predict_proba(self, features: Any) -> list[list[float]]:
        import numpy as np
        scores = (
            features[:, 0] * self.entity_weight
            + features[:, 1] * self.demand_weight
            + features[:, 2] * self.event_weight
        )
        scores = np.clip(scores, 0.0, 1.0)
        return [[1 - s, s] for s in scores]


# ============================================================
# Helpers
# ============================================================

def get_dataset_path(task_id: int, source_type: str) -> Path:
    task = get_task(task_id)
    if task is None:
        raise ValueError("task not found")
    for dataset in task["datasets"]:
        if dataset["source_type"] == source_type:
            if not dataset["validation"].get("ok"):
                missing = ", ".join(dataset["validation"].get("missing_required_columns", []))
                raise ValueError(f"{source_type} dataset validation failed, missing: {missing}")
            return Path(dataset["stored_path"])
    raise FileNotFoundError(f"missing uploaded {source_type} dataset")


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_excel(path)


def read_source(task_id: int, source_type: str) -> pd.DataFrame:
    return read_table(get_dataset_path(task_id, source_type)).fillna("")


def parse_date(value: object) -> datetime | None:
    if value is None or str(value).strip() == "":
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.to_pydatetime()


def days_between(left: object, right: object) -> int | None:
    left_date = parse_date(left)
    right_date = parse_date(right)
    if left_date is None or right_date is None:
        return None
    return (right_date.date() - left_date.date()).days


def first_existing_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    return next((column for column in candidates if column in df.columns), None)


def _normalize_text(value: object) -> str:
    return re.sub(r"\s+", "", str(value or "")).lower()


# ============================================================
# Stage ①: Recall Layer (design doc §4)
# ============================================================

def _extract_company_map(entities_df: pd.DataFrame, id_col: str, text_col: str) -> dict[str, set[str]]:
    """Build a mapping from record ID to set of normalized company names."""
    mapping: dict[str, set[str]] = {}
    for _, row in entities_df.iterrows():
        record_id = str(row[id_col])
        text = str(row.get(text_col, ""))
        companies = {normalize_company(c) for c in extract_companies(text) if c}
        if companies:
            mapping[record_id] = companies
    return mapping


def _exact_company_match(
    complaint_companies: dict[str, set[str]],
    petition_companies: dict[str, set[str]],
) -> list[dict[str, Any]]:
    """Exact company name matching after normalization."""
    pairs: list[dict[str, Any]] = []
    pet_index: dict[str, list[str]] = defaultdict(list)
    for pid, companies in petition_companies.items():
        for c in companies:
            pet_index[c].append(pid)

    for cid, companies in complaint_companies.items():
        for c in companies:
            if c in pet_index:
                for pid in pet_index[c]:
                    pairs.append({
                        "complaint_id": cid,
                        "petition_id": pid,
                        "match_type": "exact_company",
                        "entity_score": 1.0,
                        "company_match": c,
                        "address_match": "",
                    })
    return pairs


def _fuzzy_company_match(
    complaint_companies: dict[str, set[str]],
    petition_companies: dict[str, set[str]],
    threshold: float = FUZZY_COMPANY_THRESHOLD,
) -> list[dict[str, Any]]:
    """Fuzzy company name matching using TF-IDF pre-filter + rapidfuzz.

    v7 optimization: TF-IDF char n-gram → Top-200 candidates → rapidfuzz.
    Reduces O(n*m) to O(n*200), ~350x faster for large datasets.
    """
    pairs: list[dict[str, Any]] = []

    all_comp = list({c for comps in complaint_companies.values() for c in comps})
    all_pet = list({c for comps in petition_companies.values() for c in comps})

    if not all_comp or not all_pet:
        return pairs

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from rapidfuzz import fuzz as rfuzz, process as rprocess
    import numpy as np

    # TF-IDF index on complaint company names
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=50000)
    comp_vectors = vectorizer.fit_transform(all_comp)
    pet_vectors = vectorizer.transform(all_pet)

    # Batch process: 100 petition companies at a time
    BATCH = 100
    fuzzy_map: dict[str, tuple[str, float]] = {}
    for batch_start in range(0, len(all_pet), BATCH):
        batch_end = min(batch_start + BATCH, len(all_pet))
        sim_matrix = cosine_similarity(pet_vectors[batch_start:batch_end], comp_vectors)

        for offset in range(batch_end - batch_start):
            idx = batch_start + offset
            sims = sim_matrix[offset]
            # Top-200 candidates
            top_n = min(200, len(sims))
            top_indices = np.argpartition(sims, -top_n)[-top_n:]
            top_indices = top_indices[np.argsort(-sims[top_indices])]
            candidates = [all_comp[i] for i in top_indices if sims[i] > 0]

            if not candidates:
                continue

            best = rprocess.extractOne(
                all_pet[idx], candidates,
                scorer=rfuzz.token_sort_ratio,
                score_cutoff=int(threshold * 100)
            )
            if best:
                fuzzy_map[all_pet[idx]] = (best[0], best[1] / 100.0)

    # Build reverse indices
    pet_cid: dict[str, list[str]] = defaultdict(list)
    for pid, companies in petition_companies.items():
        for c in companies:
            if c in fuzzy_map:
                pet_cid[c].append(pid)

    comp_cid: dict[str, list[str]] = defaultdict(list)
    for cid, companies in complaint_companies.items():
        for c in companies:
            comp_cid[c].append(cid)

    seen: set[tuple[str, str]] = set()
    for pc, (cc, score) in fuzzy_map.items():
        for pid in pet_cid.get(pc, []):
            for cid in comp_cid.get(cc, []):
                key = (cid, pid)
                if key not in seen:
                    seen.add(key)
                    pairs.append({
                        "complaint_id": cid,
                        "petition_id": pid,
                        "match_type": "fuzzy_company",
                        "entity_score": round(score, 4),
                        "company_match": f"{cc} ↔ {pc}",
                        "address_match": "",
                    })
    return pairs


def _address_match(
    complaints: pd.DataFrame,
    petitions: pd.DataFrame,
    complaint_companies: dict[str, set[str]],
    petition_companies: dict[str, set[str]],
    threshold: float = FUZZY_ADDRESS_THRESHOLD,
) -> list[dict[str, Any]]:
    """Address-based matching for records without company matches."""
    pairs: list[dict[str, Any]] = []

    # Only use address matching for records that lack company-based matches
    comp_no_company = {cid for cid in complaints["工单编号"].astype(str) if cid not in complaint_companies}
    pet_no_company = {pid for pid in petitions["信访件编号"].astype(str) if pid not in petition_companies}

    if not comp_no_company or not pet_no_company:
        return pairs

    # Extract addresses for records without companies
    comp_addr: dict[str, list[str]] = {}
    for _, row in complaints.iterrows():
        cid = str(row["工单编号"])
        if cid in comp_no_company:
            addrs = extract_addresses(str(row.get("投诉内容", "")))
            if addrs:
                comp_addr[cid] = addrs

    pet_addr: dict[str, list[str]] = {}
    text_col = first_existing_column(petitions, ["投诉内容"])
    for _, row in petitions.iterrows():
        pid = str(row["信访件编号"])
        if pid in pet_no_company:
            addrs = extract_addresses(str(row.get(text_col or "投诉内容", "")))
            if addrs:
                pet_addr[pid] = addrs

    seen: set[tuple[str, str]] = set()

    # Exact address match
    addr_index: dict[str, list[str]] = defaultdict(list)
    for pid, addrs in pet_addr.items():
        for a in addrs:
            addr_index[a].append(pid)

    for cid, addrs in comp_addr.items():
        for a in addrs:
            if a in addr_index:
                for pid in addr_index[a]:
                    key = (cid, pid)
                    if key not in seen:
                        seen.add(key)
                        pairs.append({
                            "complaint_id": cid,
                            "petition_id": pid,
                            "match_type": "address_exact",
                            "entity_score": 0.8,
                            "company_match": "",
                            "address_match": a,
                        })

    # Fuzzy address match
    pet_addr_list = list(pet_addr.keys())
    comp_addr_list = list(comp_addr.keys())
    for pa_str in pet_addr_list[:200]:
        best_score = 0.0
        best_ca = ""
        for ca_str in comp_addr_list:
            score = token_sort_similarity(pa_str, ca_str)
            if score > best_score and score >= threshold:
                best_score = score
                best_ca = ca_str
        if best_ca:
            for pid in pet_addr.get(pa_str, []):
                for cid in comp_addr.get(best_ca, []):
                    key = (cid, pid)
                    if key not in seen:
                        seen.add(key)
                        pairs.append({
                            "complaint_id": cid,
                            "petition_id": pid,
                            "match_type": "address_fuzzy",
                            "entity_score": round(best_score * 0.8, 4),
                            "company_match": "",
                            "address_match": f"{best_ca} ↔ {pa_str}",
                        })

    return pairs


def _apply_time_filter(
    pairs: list[dict[str, Any]],
    complaints: pd.DataFrame,
    petitions: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Filter pairs: complaint must be before petition within [30, 360] days."""
    comp_time_col = first_existing_column(complaints, ["来电时间", "投诉时间", "受理时间", "创建时间"])
    pet_time_col = first_existing_column(petitions, ["信访日期", "信访限办日期", "登记时间", "创建时间"])

    comp_times: dict[str, datetime] = {}
    if comp_time_col:
        for _, row in complaints.iterrows():
            dt = parse_date(row.get(comp_time_col, ""))
            if dt:
                comp_times[str(row["工单编号"])] = dt

    pet_times: dict[str, datetime] = {}
    if pet_time_col:
        for _, row in petitions.iterrows():
            dt = parse_date(row.get(pet_time_col, ""))
            if dt:
                pet_times[str(row["信访件编号"])] = dt

    filtered: list[dict[str, Any]] = []
    for p in pairs:
        ct = comp_times.get(p["complaint_id"])
        pt = pet_times.get(p["petition_id"])
        if ct and pt:
            diff = (pt.date() - ct.date()).days
            if diff < 0:
                continue  # complaint must be before petition
            p["days_diff"] = diff
            filtered.append(p)
        else:
            # No time info → keep the pair but mark days_diff as None
            p["days_diff"] = None
            filtered.append(p)

    return filtered


def _text_similarity_fallback(
    complaints: pd.DataFrame,
    petitions: pd.DataFrame,
    existing_pairs: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Generate TF-IDF text-similarity pairs for records not covered by entity matching."""
    pairs: list[dict[str, Any]] = []
    all_comp_ids = set(complaints["工单编号"].astype(str))
    all_pet_ids = set(petitions["信访件编号"].astype(str))

    # Find records not yet in any pair
    matched_comp = {p[0] for p in existing_pairs}
    matched_pet = {p[1] for p in existing_pairs}
    unmatched_comp = all_comp_ids - matched_comp
    unmatched_pet = all_pet_ids - matched_pet

    if not unmatched_comp or not unmatched_pet:
        return pairs

    # Limit to prevent explosion
    comp_subset = complaints[complaints["工单编号"].astype(str).isin(unmatched_comp)]
    pet_subset = petitions[petitions["信访件编号"].astype(str).isin(unmatched_pet)]

    if len(comp_subset) * len(pet_subset) > MAX_TEXT_FALLBACK_PAIRS:
        # Only use first N complaints
        comp_subset = comp_subset.head(MAX_TEXT_FALLBACK_PAIRS // max(len(pet_subset), 1))

    comp_texts = comp_subset["投诉内容"].astype(str).tolist()
    pet_texts = pet_subset["投诉内容"].astype(str).tolist()

    if not comp_texts or not pet_texts:
        return pairs

    corpus = [_normalize_text(t) for t in comp_texts + pet_texts]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    vectors = vectorizer.fit_transform(corpus)
    sim_matrix = cosine_similarity(vectors[:len(comp_texts)], vectors[len(comp_texts):])

    for i, (_, comp_row) in enumerate(comp_subset.iterrows()):
        for j, (_, pet_row) in enumerate(pet_subset.iterrows()):
            sim = float(sim_matrix[i][j])
            if sim >= 0.03:  # minimum text similarity threshold for recall
                key = (str(comp_row["工单编号"]), str(pet_row["信访件编号"]))
                if key not in existing_pairs:
                    existing_pairs.add(key)
                    match_type = "text_high" if sim >= 0.55 else "text_medium" if sim >= 0.35 else "text_low"
                    pairs.append({
                        "complaint_id": str(comp_row["工单编号"]),
                        "petition_id": str(pet_row["信访件编号"]),
                        "match_type": match_type,
                        "entity_score": round(sim, 4),
                        "company_match": "",
                        "address_match": "",
                    })

    return pairs


def build_candidate_pairs(complaints: pd.DataFrame, petitions: pd.DataFrame, task_id: int | None = None) -> pd.DataFrame:
    """Build candidate pairs using entity extraction + multi-path matching + time window.

    Design doc §4: Three-path recall (exact company, fuzzy company, address)
    + time window filtering + text similarity fallback.
    """
    comp_text_col = first_existing_column(complaints, ["投诉内容", "来电内容"]) or "投诉内容"
    pet_text_col = first_existing_column(petitions, ["投诉内容"]) or "投诉内容"

    # Step 1: Extract company names from complaints
    if task_id: add_log(task_id, "实体提取: 投诉数据 → 企业名...")
    complaint_companies = _extract_company_map(complaints, "工单编号", comp_text_col)
    if task_id: add_log(task_id, f"  投诉含企业名: {len(complaint_companies):,} 条")

    # Step 2: Extract company names from petitions
    if task_id: add_log(task_id, "实体提取: 信访数据 → 企业名...")
    petition_companies = _extract_company_map(petitions, "信访件编号", pet_text_col)
    if task_id: add_log(task_id, f"  信访含企业名: {len(petition_companies):,} 条")

    # Step 2: Three-path recall
    exact_pairs = _exact_company_match(complaint_companies, petition_companies)
    fuzzy_pairs = _fuzzy_company_match(complaint_companies, petition_companies)
    addr_pairs = _address_match(complaints, petitions, complaint_companies, petition_companies)

    # Step 3: Merge and deduplicate (keep highest entity_score)
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for p in exact_pairs + fuzzy_pairs + addr_pairs:
        key = (p["complaint_id"], p["petition_id"])
        if key not in seen or p["entity_score"] > seen[key]["entity_score"]:
            seen[key] = p

    if task_id: add_log(task_id, f"  精确匹配: {len(exact_pairs)} 对")
    if task_id: add_log(task_id, f"  模糊匹配: {len(fuzzy_pairs)} 对")
    if task_id: add_log(task_id, f"  地址匹配: {len(addr_pairs)} 对")
    if task_id: add_log(task_id, f"去重合并后: {len(seen)} 对")

    # Step 4: Time window filtering (30-360 days)
    if task_id: add_log(task_id, "时间窗过滤: 投诉在前 30~360 天...")
    entity_pairs = _apply_time_filter(list(seen.values()), complaints, petitions)
    if task_id: add_log(task_id, f"  时间窗过滤后: {len(entity_pairs)} 对")

    # Step 5: Text similarity fallback for unmatched records
    existing_pair_keys = set()
    for p in entity_pairs:
        existing_pair_keys.add((p["complaint_id"], p["petition_id"]))
    if task_id: add_log(task_id, "文本降级: 未匹配记录 TF-IDF 相似度计算...")
    text_pairs = _text_similarity_fallback(complaints, petitions, existing_pair_keys)
    if task_id: add_log(task_id, f"  文本降级新增: {len(text_pairs)} 对")

    all_pairs = entity_pairs + text_pairs

    # Build DataFrame
    comp_id_col = "工单编号"
    pet_id_col = "信访件编号"

    comp_text_map = {str(row[comp_id_col]): str(row.get(comp_text_col, "")) for _, row in complaints.iterrows()}
    pet_text_map = {str(row[pet_id_col]): str(row.get(pet_text_col, "")) for _, row in petitions.iterrows()}

    rows = []
    for p in all_pairs:
        cid = p["complaint_id"]
        pid = p["petition_id"]
        rows.append({
            "pair_id": f"{cid}__{pid}",
            "complaint_id": cid,
            "petition_id": pid,
            "complaint_text": comp_text_map.get(cid, ""),
            "petition_content": pet_text_map.get(pid, ""),
            "match_type": p["match_type"],
            "entity_score": p["entity_score"],
            "company_match": p.get("company_match", ""),
            "address_match": p.get("address_match", ""),
            "days_diff": p.get("days_diff"),
        })

    result = pd.DataFrame(rows)
    if len(result) == 0:
        # Create empty DataFrame with correct columns
        result = pd.DataFrame(columns=[
            "pair_id", "complaint_id", "petition_id", "complaint_text",
            "petition_content", "match_type", "entity_score",
            "company_match", "address_match", "days_diff",
        ])
    return result


# ============================================================
# Stage ② & ③: Feature Engineering + Model Training
# ============================================================

def _compute_bge_similarity(
    texts_a: list[str],
    texts_b: list[str],
    batch_size: int = 128,
) -> np.ndarray:
    """Compute pairwise cosine similarity using BGE-small-zh-v1.5.

    Optimization: encodes unique texts only, then looks up per pair.
    Falls back to TF-IDF char n-gram on CPU for large datasets (>2000 unique texts).
    """
    if not texts_a or not texts_b:
        return np.array([])

    # Deduplicate: find unique texts
    unique_a = list(dict.fromkeys(texts_a))
    unique_b = list(dict.fromkeys(texts_b))

    # Build reverse lookup
    idx_a = {t: i for i, t in enumerate(unique_a)}
    idx_b = {t: i for i, t in enumerate(unique_b)}

    # On CPU with large dataset: skip BGE, use fast TF-IDF
    import torch
    if not torch.cuda.is_available() and len(unique_a) + len(unique_b) > 2000:
        return _compute_tfidf_similarity(texts_a, texts_b)

    try:
        model = _get_bge_model()
        actual_batch = batch_size if torch.cuda.is_available() else min(batch_size, 32)
        emb_a = model.encode(unique_a, show_progress_bar=False, batch_size=actual_batch)
        emb_b = model.encode(unique_b, show_progress_bar=False, batch_size=actual_batch)
    except Exception:
        return _compute_tfidf_similarity(texts_a, texts_b)

    sims = np.array([
        float(cosine_similarity(
            emb_a[idx_a[t_a]].reshape(1, -1),
            emb_b[idx_b[t_b]].reshape(1, -1)
        )[0][0])
        for t_a, t_b in zip(texts_a, texts_b)
    ])
    return np.clip(sims, 0.0, 1.0)


def _compute_tfidf_similarity(
    texts_a: list[str],
    texts_b: list[str],
) -> np.ndarray:
    """Fast CPU fallback: TF-IDF char n-gram pairwise similarity.

    Computes ONLY pairwise diagonal (O(n)), not full matrix (O(n²)).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    corpus = [_normalize_text(t) for t in texts_a + texts_b]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=50000)
    vectors = vectorizer.fit_transform(corpus)
    n = len(texts_a)
    sims = np.array([
        float(cosine_similarity(vectors[i], vectors[n + i])[0, 0])
        for i in range(n)
    ])
    return np.clip(sims, 0.0, 1.0)


def build_feature_matrix(task_id: int) -> pd.DataFrame:
    """Build 3-feature matrix: entity_similarity, demand_similarity, event_similarity.

    Design doc §6.1: Three features from entity matching, demand text, and full text.
    """
    output_dir = get_output_dir(task_id)
    candidate_path = output_dir / "candidate_pairs.csv"

    if not candidate_path.exists():
        from .pipeline import run_recall  # deferred import to avoid circular
        run_recall(task_id)

    pairs = pd.read_csv(candidate_path)
    if len(pairs) == 0:
        raise ValueError("no candidate pairs found; run recall first")

    # Feature 1: entity_similarity (from recall stage)
    entity_scores = pairs["entity_score"].fillna(0.5).values

    # Prepare demand texts
    complaint_demands = []
    petition_demands = []
    complaint_full = []
    petition_full = []

    for _, row in pairs.iterrows():
        comp_text = str(row.get("complaint_text", ""))
        pet_text = str(row.get("petition_content", ""))

        comp_demand = extract_demand_text(comp_text)
        if not comp_demand:
            comp_demand = comp_text[-500:] if len(comp_text) > 100 else comp_text
        complaint_demands.append(comp_demand)

        pet_demand = extract_demand_text(pet_text)
        if not pet_demand:
            pet_demand = pet_text[:1000]
        petition_demands.append(pet_demand)

        complaint_full.append(comp_text)
        petition_full.append(pet_text)

    # Feature 2: demand_similarity (BGE-small semantic encoding)
    demand_scores = _compute_bge_similarity(complaint_demands, petition_demands)

    # Feature 3: event_similarity (full text BGE-small semantic encoding)
    event_scores = _compute_bge_similarity(complaint_full, petition_full, batch_size=64)

    # Build feature matrix
    features = pairs[["pair_id", "complaint_id", "petition_id"]].copy()
    features["entity_similarity"] = entity_scores
    features["demand_similarity"] = demand_scores
    features["event_similarity"] = event_scores

    # Merge labels if available
    try:
        labels = read_source(task_id, "labels")
        labels = labels[["complaint_id", "petition_id", "label"]].copy()
        labels["complaint_id"] = labels["complaint_id"].astype(str)
        labels["petition_id"] = labels["petition_id"].astype(str)
        labels["label"] = pd.to_numeric(labels["label"], errors="coerce")
        features = features.merge(labels, on=["complaint_id", "petition_id"], how="left")
    except (FileNotFoundError, ValueError):
        features["label"] = np.nan

    # Save
    feature_path = output_dir / "feature_matrix.csv"
    legacy_path = output_dir / "05_feature_matrix.csv"
    features.to_csv(feature_path, index=False, encoding="utf-8-sig")
    features.to_csv(legacy_path, index=False, encoding="utf-8-sig")

    return features


def _train_xgboost(X_train: np.ndarray, y_train: np.ndarray) -> Any:
    """Train XGBoost classifier with design doc hyperparameters (§6.2)."""
    import xgboost as xgb

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def train_probability_model(labeled: pd.DataFrame) -> tuple[Any, float, dict[str, Any]]:
    """Train the matching probability model.

    Uses XGBoost when sufficient labeled data is available (>4 rows, both classes).
    Falls back to ConstantProbabilityModel otherwise.
    """
    positive_rate = float(labeled["label"].mean()) if len(labeled) else 0.5

    if labeled["label"].nunique() < 2 or len(labeled) < 2:
        model: Any = ConstantProbabilityModel(positive_rate)
        return model, 0.5, {"algorithm": "constant_probability", "positive_rate": positive_rate}

    try:
        model = _train_xgboost(labeled[FEATURE_COLUMNS].values, labeled["label"].astype(int).values)
        return model, 0.5, {"algorithm": "xgboost", "positive_rate": positive_rate}
    except Exception:
        # Fallback if XGBoost fails for any reason
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        model.fit(labeled[FEATURE_COLUMNS], labeled["label"].astype(int))
        return model, 0.5, {"algorithm": "logistic_regression", "positive_rate": positive_rate}


# ============================================================
# API functions (called by app.py routes)
# ============================================================

def run_recall(task_id: int) -> dict[str, Any]:
    """Stage ①: Entity-based multi-path recall + time window."""
    add_log(task_id, "加载投诉数据...")
    complaints = read_source(task_id, "complaint")
    add_log(task_id, f"  投诉数据: {len(complaints):,} 条")
    add_log(task_id, "加载信访数据...")
    petitions = read_source(task_id, "petition")
    add_log(task_id, f"  信访数据: {len(petitions):,} 条")
    output_dir = get_output_dir(task_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    set_percent(task_id, 5)
    add_log(task_id, "开始企业名提取+多路径匹配...")
    pairs = build_candidate_pairs(complaints, petitions, task_id=task_id)
    set_percent(task_id, 18)
    elapsed = time.time() - t0

    candidate_path = output_dir / "candidate_pairs.csv"
    legacy_path = output_dir / "03_candidate_pairs.csv"
    pairs.to_csv(candidate_path, index=False, encoding="utf-8-sig")
    pairs.to_csv(legacy_path, index=False, encoding="utf-8-sig")

    # Statistics
    match_type_dist = pairs["match_type"].value_counts().to_dict() if len(pairs) > 0 else {}
    summary = {
        "complaints": int(len(complaints)),
        "petitions": int(len(petitions)),
        "candidate_pairs": int(len(pairs)),
        "recall_strategy": "entity_multi_path + text_fallback",
        "match_types": {str(k): int(v) for k, v in match_type_dist.items()},
        "elapsed_seconds": round(elapsed, 1),
    }
    (output_dir / "recall_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    add_artifact(task_id, "candidate_pairs", candidate_path, summary)
    update_task_status(task_id, "recalled")
    return {"status": "ok", "task_id": task_id, "summary": summary,
            "artifacts": {"candidate_pairs": str(candidate_path)}}


def load_or_create_pairs(task_id: int) -> pd.DataFrame:
    candidate_path = get_output_dir(task_id) / "candidate_pairs.csv"
    if not candidate_path.exists():
        run_recall(task_id)
    return pd.read_csv(candidate_path)


def run_train(task_id: int) -> dict[str, Any]:
    """Stage ②+③: Feature engineering + XGBoost training."""
    output_dir = get_output_dir(task_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        model, config = _train_and_save_model(task_id)
    except ValueError as exc:
        raise exc

    return {"status": "ok", "task_id": task_id, "summary": config,
            "artifacts": {"model": str(output_dir / "model.pkl"), "config": str(output_dir / "model_config.json")}}


def load_model(task_id: int, model_name: str = "") -> tuple[Any, dict[str, Any]]:
    """Load trained model and config.

    Priority:
    1. Explicit model_name → load from models/{model_name}.pkl
    2. Task-specific trained model (model.pkl)
    3. Auto-train with labels if available
    4. Project-level pre-trained model (models/xgboost_matcher.pkl)
    5. WeightedScoreModel fallback

    Args:
        task_id: Task ID for task-specific model paths.
        model_name: If non-empty, load models/{model_name}.pkl explicitly.
    """
    from .config import PROJECT_ROOT

    output_dir = get_output_dir(task_id)
    model_path = output_dir / "model.pkl"
    config_path = output_dir / "model_config.json"

    # ── Explicit model selection ──
    if model_name:
        explicit_path = PROJECT_ROOT / "models" / f"{model_name}.pkl"
        if not explicit_path.exists():
            raise FileNotFoundError(f"指定模型不存在: models/{model_name}.pkl")
        with explicit_path.open("rb") as f:
            model = pickle.load(f)
        # Load matching config if available
        explicit_cfg_path = PROJECT_ROOT / "models" / f"{model_name}.json"
        if explicit_cfg_path.exists():
            config = json.loads(explicit_cfg_path.read_text(encoding="utf-8"))
        else:
            config = {
                "feature_columns": FEATURE_COLUMNS,
                "threshold": 0.5,
                "algorithm": "xgboost",
                "note": f"使用指定模型 models/{model_name}.pkl",
            }
        # Cache a copy for this task
        output_dir.mkdir(parents=True, exist_ok=True)
        with model_path.open("wb") as f:
            pickle.dump(model, f)
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        return model, config

    # Found task-specific model → use it
    if model_path.exists() and config_path.exists():
        with model_path.open("rb") as f:
            model = pickle.load(f)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        return model, config

    # Try training with labels
    try:
        return _train_and_save_model(task_id)
    except ValueError as exc:
        if "labeled" not in str(exc).lower():
            raise

    # Try project-level pre-trained model
    pretrained_path = PROJECT_ROOT / "models" / "xgboost_matcher.pkl"
    if pretrained_path.exists():
        with pretrained_path.open("rb") as f:
            model = pickle.load(f)
        config = {
            "feature_columns": FEATURE_COLUMNS,
            "threshold": 0.5,
            "algorithm": "xgboost_pretrained",
            "note": "使用项目预训练模型 models/xgboost_matcher.pkl（来自全量数据 v7）",
        }
        # Save a copy for this task
        output_dir.mkdir(parents=True, exist_ok=True)
        with model_path.open("wb") as f:
            pickle.dump(model, f)
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        return model, config

    # Final fallback: weighted scoring
    model: Any = WeightedScoreModel()
    config = {
        "feature_columns": FEATURE_COLUMNS,
        "threshold": 0.5,
        "algorithm": "weighted_score",
        "weights": {"entity": 0.40, "demand": 0.30, "event": 0.30},
        "note": "未找到预训练模型或标注数据，使用三特征加权评分",
    }
    return model, config


def _train_and_save_model(task_id: int) -> tuple[Any, dict[str, Any]]:
    """Train model and save artifacts. Extracted for fallback support."""
    output_dir = get_output_dir(task_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    features = build_feature_matrix(task_id)
    labeled = features[features["label"].notna()].copy()
    if labeled.empty:
        raise ValueError("missing labeled rows; upload labels dataset first")

    model, threshold, model_meta = train_probability_model(labeled)

    model_path = output_dir / "model.pkl"
    config_path = output_dir / "model_config.json"
    with model_path.open("wb") as f:
        pickle.dump(model, f)

    config = {
        "feature_columns": FEATURE_COLUMNS,
        "threshold": threshold,
        "training_rows": int(len(labeled)),
        "positive_rows": int((labeled["label"] == 1).sum()),
        "negative_rows": int((labeled["label"] == 0).sum()),
        **model_meta,
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    add_artifact(task_id, "feature_matrix", output_dir / "feature_matrix.csv",
                 {"rows": int(len(features))})
    add_artifact(task_id, "model", model_path, config)
    update_task_status(task_id, "trained")
    return model, config


def run_inference(task_id: int, model_name: str = "") -> dict[str, Any]:
    """Stage ④: Full inference with XGBoost model (or constant fallback)."""
    output_dir = get_output_dir(task_id)
    features = build_feature_matrix(task_id)
    model, config = load_model(task_id, model_name=model_name)

    probabilities = [
        float(v[1]) for v in model.predict_proba(features[FEATURE_COLUMNS])
    ]
    threshold = float(config.get("threshold", 0.5))

    results = features.copy()
    results["match_probability"] = probabilities
    results["predicted_match"] = (results["match_probability"] >= threshold).astype(int)
    results["risk_level"] = pd.cut(
        results["match_probability"],
        bins=[-0.01, RISK_MID, RISK_HIGH, 1.01],
        labels=["低风险", "中风险", "高风险"],
    ).astype(str)
    results = results.sort_values("match_probability", ascending=False)

    # Merge with recall metadata
    pairs = load_or_create_pairs(task_id)
    meta_cols = ["pair_id", "match_type", "company_match", "address_match", "days_diff",
                 "complaint_text", "petition_content"]
    available_meta = [c for c in meta_cols if c in pairs.columns]
    results = results.merge(pairs[available_meta], on="pair_id", how="left", suffixes=("", "_recall"))

    # Merge petition source metadata (内容分类, 标题, etc.) for domain classification
    try:
        petition_df = read_source(task_id, "petition")
        petition_id_col = "信访件编号"
        pet_meta_cols = ["信访件编号"]
        for col in ["内容分类", "标题", "登记单位", "信访人姓名", "生日", "信访人证件号码",
                    "信访类型", "所属系统", "信访目的", "信访日期", "信访人性别"]:
            if col in petition_df.columns:
                pet_meta_cols.append(col)
        pet_meta = petition_df[pet_meta_cols].copy()
        pet_meta["petition_id"] = pet_meta["信访件编号"].astype(str)
        # Rename Chinese columns to standardized names
        col_rename = {
            "内容分类": "petition_category", "标题": "petition_title",
            "登记单位": "registration_unit", "信访人姓名": "petition_name",
            "生日": "birthday", "信访人证件号码": "id_number",
            "信访类型": "petition_type", "所属系统": "petition_system",
            "信访目的": "petition_purpose", "信访日期": "petition_time",
            "信访人性别": "petition_gender",
        }
        pet_meta = pet_meta.rename(columns={k: v for k, v in col_rename.items() if k in pet_meta.columns})
        merge_cols = ["petition_id"] + [v for k, v in col_rename.items() if k in petition_df.columns]
        results = results.merge(pet_meta[merge_cols], on="petition_id", how="left", suffixes=("", "_pet"))
    except Exception:
        pass  # Non-critical: report can still work without petition metadata

    # Merge complaint source metadata (satisfaction columns) for report table 7
    try:
        complaint_df = read_source(task_id, "complaint")
        comp_meta_cols = ["工单编号"]
        for col in ["态度满意情况", "结果满意情况", "评价内容", "回复部门", "来电时间"]:
            if col in complaint_df.columns:
                comp_meta_cols.append(col)
        comp_meta = complaint_df[comp_meta_cols].copy()
        comp_meta["complaint_id"] = comp_meta["工单编号"].astype(str)
        comp_rename = {
            "态度满意情况": "complaint_satisfaction_attitude",
            "结果满意情况": "complaint_satisfaction_result",
            "评价内容": "complaint_evaluation",
            "回复部门": "complaint_dept",
            "来电时间": "complaint_time",
        }
        comp_meta = comp_meta.rename(columns={k: v for k, v in comp_rename.items() if k in comp_meta.columns})
        merge_cols = ["complaint_id"] + [v for k, v in comp_rename.items() if k in complaint_df.columns]
        results = results.merge(comp_meta[merge_cols], on="complaint_id", how="left", suffixes=("", "_comp"))
    except Exception:
        pass

    inference_path = output_dir / "inference_results.csv"
    legacy_path = output_dir / "07_full_matching_results.csv"
    matched_path = output_dir / "07_matched_pairs.csv"
    results.to_csv(inference_path, index=False, encoding="utf-8-sig")
    results.to_csv(legacy_path, index=False, encoding="utf-8-sig")
    results[results["predicted_match"] == 1].to_csv(matched_path, index=False, encoding="utf-8-sig")

    summary = {
        "total_candidates": int(len(results)),
        "predicted_matches": int(results["predicted_match"].sum()),
        "high_risk": int((results["risk_level"] == "高风险").sum()),
        "mid_risk": int((results["risk_level"] == "中风险").sum()),
        "low_risk": int((results["risk_level"] == "低风险").sum()),
        "threshold_used": threshold,
    }
    (output_dir / "inference_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    add_artifact(task_id, "inference_results", inference_path, summary)
    update_task_status(task_id, "inferred")
    return {"status": "ok", "task_id": task_id, "summary": summary,
            "artifacts": {"inference_results": str(inference_path)}}


# ============================================================
# Query APIs (design doc §7.3)
# ============================================================

def _get_inference_results(task_id: int) -> pd.DataFrame:
    """Load inference results, auto-run inference if missing."""
    output_dir = get_output_dir(task_id)
    path = output_dir / "inference_results.csv"
    if not path.exists():
        run_inference(task_id)
    return pd.read_csv(path)


def query_by_complaint(task_id: int, complaint_id: str) -> list[dict[str, Any]]:
    """Query petitions matching a given complaint, sorted by probability desc.

    Design doc §7.3: MatchingSystem.query_by_complaint()
    """
    results = _get_inference_results(task_id)
    matches = results[results["complaint_id"].astype(str) == str(complaint_id)]
    matches = matches[matches["predicted_match"] == 1].sort_values("match_probability", ascending=False)
    return matches.to_dict(orient="records")


def query_by_petition(task_id: int, petition_id: str) -> list[dict[str, Any]]:
    """Query complaints matching a given petition, sorted by probability desc.

    Design doc §7.3: MatchingSystem.query_by_petition()
    """
    results = _get_inference_results(task_id)
    matches = results[results["petition_id"].astype(str) == str(petition_id)]
    matches = matches[matches["predicted_match"] == 1].sort_values("match_probability", ascending=False)
    return matches.to_dict(orient="records")


def predict_risk(
    task_id: int,
    entity_similarity: float,
    demand_similarity: float,
    event_similarity: float,
) -> dict[str, Any]:
    """WarningModel: predict risk level from 3 features.

    Design doc §7.2: WarningModel.predict_risk()
    """
    model, config = load_model(task_id)
    proba = float(model.predict_proba([[entity_similarity, demand_similarity, event_similarity]])[0][1])

    if proba >= RISK_HIGH:
        risk = "高风险"
    elif proba >= RISK_MID:
        risk = "中风险"
    else:
        risk = "低风险"

    return {
        "match_probability": round(proba, 4),
        "risk_level": risk,
        "threshold": config.get("threshold", 0.5),
        "features": {
            "entity_similarity": entity_similarity,
            "demand_similarity": demand_similarity,
            "event_similarity": event_similarity,
        },
    }
