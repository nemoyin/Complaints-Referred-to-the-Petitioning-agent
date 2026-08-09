"""
黄金处理时效分析 — 生存分析 + 最优阈值搜索 + 反事实推演

Methodology:
  将"投诉→信访"转化视为生存分析事件，
  从已匹配对数据的 days_diff 分布中找出各领域的最优处理时效窗口。

Output:
  - 完整报告/黄金处理时效_结果数据.csv    按领域阈值与反事实推演结果
  - 完整报告/黄金处理时效_KM曲线数据.csv   KM生存函数各时间点值
  - 供 code/11_golden_time_viz.py 消费的 JSON 中间数据
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ── 路径 ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORT_DIR = PROJECT_ROOT / "完整报告"

# ── 分桶配置（与 domain_config.json 一致） ──
TIME_BIN_LIMITS = [0, 6, 11, 16, 31, 61, 91, 181, 361, 99999]
TIME_BIN_LABELS = [
    "<=5天", "6~10天", "11~15天", "16~30天",
    "31~60天", "61~90天", "91~180天", "181~360天", ">360天",
]
TIME_BIN_UPPER = [5, 10, 15, 30, 60, 90, 180, 360, 99999]  # 各区间的上界

# CSV 列名（不含"天"后缀，与 domain_config.json 的 labels 对应）
CSV_BIN_COLS = ["<=5", "6~10", "11~15", "16~30", "31~60", "61~90", "91~180", "181~360", ">360"]

# ── 5天颗粒度分桶（从原始数据重分桶时使用） ──
BIN5_STEP = 5
BIN5_MAX = 540
BIN5_LIMITS = list(range(0, BIN5_MAX + 1, BIN5_STEP)) + [99999]
BIN5_LABELS = [f"{i}-{i+BIN5_STEP-1}天" for i in range(0, BIN5_MAX, BIN5_STEP)] + [f">{BIN5_MAX}天"]
BIN5_UPPER = list(range(BIN5_STEP, BIN5_MAX + 1, BIN5_STEP)) + [99999]

# 分析模式
BIN_MODE = "5day"  # "csv" = 原始CSV分桶, "5day" = 5天均匀分桶


# ══════════════════════════════════════════════════
#  1. 数据读取
# ══════════════════════════════════════════════════

def read_conversion_csv() -> pd.DataFrame:
    """读取初次转化时间统计.csv，返回行: 领域, 转化信访事项数, 各分桶计数."""
    csv_path = REPORT_DIR / "初次转化时间统计.csv"
    if not csv_path.exists():
        # 尝试从其他位置读取
        csv_path = PROJECT_ROOT / "完整报告" / "初次转化时间统计.csv"
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    # 第一列为领域名
    df.rename(columns={df.columns[0]: "领域"}, inplace=True)
    return df


def read_detail_data() -> pd.DataFrame | None:
    """读取匹配对的 days_diff 明细数据（有则用，无则降级为纯分桶分析）."""
    candidates = [
        DATA_DIR / "07_matched_pairs_v2.csv",
        DATA_DIR / "07_matched_pairs.csv",
        DATA_DIR / "07_high_confidence_matches_v2.csv",
    ]
    for p in candidates:
        if p.exists():
            df = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
            # 确保包含必要列
            if "days_diff" in df.columns:
                return df
    return None


def read_raw_bin5(
    min_prob: float = 0.70,
    max_days: int = 540,
) -> pd.DataFrame:
    """从原始匹配对数据读取并重分桶为5天颗粒度.

    流程：
      1. 读取 data/07_matched_pairs_v2.csv
      2. 按 match_probability >= min_prob 过滤
      3. 按 petition_id 取最小 days_diff（首次转化时间）
      4. 对 petition_category 做领域分类
      5. 按5天间隔分桶

    Returns
    -------
    pd.DataFrame with columns:
        领域, 转化信访事项数, 平均转化时间(天),
        "0-4天", "5-9天", ..., "535-539天", ">540天"
    """
    import sys as _sys
    _project_root = Path(__file__).resolve().parent.parent
    if str(_project_root / "webapp") not in _sys.path:
        _sys.path.insert(0, str(_project_root / "webapp"))
    from domain_classifier import classify_domain

    # 读取原始数据
    path = DATA_DIR / "07_matched_pairs_v2.csv"
    if not path.exists():
        path = DATA_DIR / "07_matched_pairs.csv"
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    print(f"  原始数据: {len(df)} 条匹配对")

    # 过滤概率
    prob_col = next((c for c in ["match_probability", "probability"] if c in df.columns), None)
    if prob_col:
        df[prob_col] = pd.to_numeric(df[prob_col], errors="coerce")
        before = len(df)
        df = df[df[prob_col] >= min_prob].copy()
        print(f"  概率 >= {min_prob} 过滤: {before} → {len(df)}")

    # 先诉后访（days_diff > 0）
    df["days_diff"] = pd.to_numeric(df["days_diff"], errors="coerce")
    df = df[df["days_diff"] > 0].copy()

    # 按 petition_id 取最小 days_diff（首次转化）
    first = df.loc[df.groupby("petition_id")["days_diff"].idxmin()].copy()
    # 截断到 max_days
    first = first[first["days_diff"] <= max_days].copy()
    print(f"  首次转化事件（去重后）: {len(first)} 件")

    # 领域分类
    cat_col = next((c for c in ["petition_category", "category"] if c in first.columns), None)
    if cat_col:
        first["领域"] = first[cat_col].fillna("").apply(classify_domain)
    else:
        first["领域"] = "其他"

    # 5天分桶
    first["_bin"] = pd.cut(
        first["days_diff"],
        bins=BIN5_LIMITS,
        labels=BIN5_LABELS,
        right=False,
    )

    # 按领域聚合统计
    rows = []
    for domain, grp in first.groupby("领域"):
        total = len(grp)
        mean_days = round(grp["days_diff"].mean(), 1)
        bin_counts = grp["_bin"].value_counts()
        row_data = {
            "领域": domain,
            "转化信访事项数": total,
            "平均转化时间(天)": mean_days,
        }
        for label in BIN5_LABELS:
            row_data[label] = int(bin_counts.get(label, 0))
        rows.append(row_data)

    result = pd.DataFrame(rows)
    result.sort_values("转化信访事项数", ascending=False, inplace=True)

    # 合计行
    total_row = {
        "领域": "合计",
        "转化信访事项数": result["转化信访事项数"].sum(),
        "平均转化时间(天)": round(first["days_diff"].mean(), 1),
    }
    all_bins = first["_bin"].value_counts()
    for label in BIN5_LABELS:
        total_row[label] = int(all_bins.get(label, 0))

    result = pd.concat(
        [pd.DataFrame([total_row]), result],
        ignore_index=True,
    )
    return result


# ══════════════════════════════════════════════════
#  2. 生存分析（从分桶数据 → 离散 KM 估计）
# ══════════════════════════════════════════════════

def compute_km_survival(
    bin_counts: np.ndarray,
    total_n: int,
    time_uppers: list[int] | None = None,
) -> dict[str, Any]:
    """从分桶数据计算 Kaplan-Meier 离散生存函数.

    Parameters
    ----------
    bin_counts : np.ndarray
        每个时间区间的转化事件数（长度 = 桶数）
    total_n : int
        该领域的总投诉数（进入队列的总数）
    time_uppers : list[int] | None
        每个时间区间的上界天数。为 None 时使用 TIME_BIN_UPPER。

    Returns
    -------
    dict with keys:
        time_points : 区间上界（用于绘图）
        survival_probs : S(t) 在每个时间点的值
        hazard_rates : h(t) 每个区间的条件转化概率
        cumulative_hazard : H(t) 累计风险
    """
    if time_uppers is None:
        time_uppers = TIME_BIN_UPPER
    n_at_risk = total_n
    survival = 1.0
    surv_probs = []
    hazard_rates = []
    cum_hazard = 0.0
    time_points = []

    # 使用传入的 time_uppers（兼容任意数量的分桶）
    for i in range(len(bin_counts)):
        d_i = int(bin_counts[i])
        if n_at_risk <= 0:
            surv_probs.append(0.0)
            hazard_rates.append(0.0)
            time_points.append(time_uppers[i])
            continue

        # 风险率（条件转化概率）
        h_i = d_i / n_at_risk
        hazard_rates.append(round(h_i, 6))

        # KM 生存率
        if d_i > 0:
            survival *= (1 - d_i / n_at_risk)
        surv_probs.append(round(survival, 6))

        # 累计风险（Nelson-Aalen）
        cum_hazard += h_i

        # 时间点取区间上界
        time_points.append(time_uppers[i])

        # 下一区间 at-risk 人数减少
        n_at_risk -= d_i

    return {
        "time_points": time_points,
        "survival_probs": surv_probs,
        "hazard_rates": hazard_rates,
        "cumulative_hazard": round(cum_hazard, 6),
        "final_survival": surv_probs[-1] if surv_probs else 1.0,
    }


def domain_km_analysis(
    df: pd.DataFrame,
    bin_cols: list[str] | None = None,
    time_uppers: list[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """对每个领域做 KM 生存分析.

    Parameters
    ----------
    df : pd.DataFrame
        列: 领域, 转化信访事项数, <bin1>, <bin2>, ...
    bin_cols : list[str] | None
        分桶列名列表。为 None 时自动检测（CSV_BIN_COLS 或 BIN5_LABELS）。
    time_uppers : list[int] | None
        每个分桶的时间上界。为 None 时根据 bin_cols 自动确定。

    Returns
    -------
    {领域名: {生存分析结果}}
    """
    # 自动检测分桶列
    if bin_cols is None:
        bin_cols = CSV_BIN_COLS
        if BIN5_LABELS[0] in df.columns:
            bin_cols = BIN5_LABELS
    # 自动检测 time_uppers
    if time_uppers is None:
        if len(bin_cols) > 0 and BIN5_LABELS[0] in df.columns:
            time_uppers = BIN5_UPPER
        else:
            time_uppers = TIME_BIN_UPPER
    results: dict[str, dict[str, Any]] = {}

    for _, row in df.iterrows():
        domain = str(row["领域"]).strip()
        total = int(row["转化信访事项数"])
        counts = np.array([int(row.get(c, 0)) for c in bin_cols], dtype=float)

        # 跳过合计行（最后单独处理）
        if domain == "合计":
            continue

        km = compute_km_survival(counts, total, time_uppers=time_uppers)
        # 附加领域元数据
        km["领域"] = domain
        km["总转化数"] = total
        km["平均转化天数"] = float(row.get("平均转化时间(天)", 0))
        results[domain] = km

    # 合计行
    total_row = df[df["领域"].str.strip() == "合计"]
    if len(total_row) > 0:
        total_counts = np.array(
            [int(total_row.iloc[0].get(c, 0)) for c in bin_cols], dtype=float
        )
        total_n = int(total_row.iloc[0]["转化信访事项数"])
        km_total = compute_km_survival(total_counts, total_n, time_uppers=time_uppers)
        km_total["领域"] = "合计"
        km_total["总转化数"] = total_n
        km_total["平均转化天数"] = float(total_row.iloc[0].get("平均转化时间(天)", 0))
        results["合计"] = km_total

    return results


# ══════════════════════════════════════════════════
#  3. 最优阈值搜索
# ══════════════════════════════════════════════════

def find_optimal_threshold(
    km_result: dict[str, Any],
    method: str = "coverage60",
    min_days: int = 15,
    max_days: int = 90,
) -> dict[str, Any]:
    """寻找该领域的最优处理时效阈值.

    核心逻辑：找到能覆盖大多数转化的最短时间，同时考虑行政可行性。

    支持的方法:
    - "coverage60" (默认): 取累计转化率首次达到60%的时间点。
      如果不到60%就取最后一个时间点；再 clamp 到 [min_days, max_days]。
      意义：在此时间前处理可覆盖大多数潜在转化。

    Parameters
    ----------
    km_result : dict
        domain_km_analysis 返回的单个领域结果
    method : str
        "coverage60" - 累计转化率60%覆盖
        "coverate70" - 累计转化率70%覆盖
        "median_based" - 中位数 * 0.7
        "p80" - 覆盖80%可预防转化的时间点
    min_days : int
        最小可行阈值（行政上不可低于此值）
    max_days : int
        最大可行阈值（超过此值无实际意义）

    Returns
    -------
    dict with keys:
        threshold_days : 建议处理时效（天）
        preventable_ratio : 理论可预防比例（超过阈值的转化占比）
        method : 使用的搜索方法
        rationale : 方法论说明
    """
    time_pts = np.array(km_result["time_points"])
    surv_probs = np.array(km_result["survival_probs"])
    conversion_ratio = 1.0 - surv_probs  # 累计转化率 F(t)

    if method == "coverage60":
        target_ratio = 0.60
        idx = int(np.searchsorted(conversion_ratio, target_ratio, side="left"))
        idx = min(idx, len(time_pts) - 1)
    elif method == "coverage70":
        target_ratio = 0.70
        idx = int(np.searchsorted(conversion_ratio, target_ratio, side="left"))
        idx = min(idx, len(time_pts) - 1)
    elif method == "median_based":
        # 用中位数 * 0.7 留余量
        median_idx = int(np.searchsorted(conversion_ratio, 0.50, side="left"))
        median_days = time_pts[median_idx] if median_idx < len(time_pts) else time_pts[-1]
        target_days = int(median_days * 0.7 + 0.5)
        # 找到最近的 time_pts
        idx = int(np.searchsorted(time_pts, target_days, side="left"))
        idx = min(idx, len(time_pts) - 1)
    elif method == "p80":
        idx = int(np.searchsorted(surv_probs, 0.20, side="left"))
        idx = min(idx, len(time_pts) - 1)
    else:
        idx = len(time_pts) - 1

    raw_days = time_pts[idx]
    # 应用可行域约束：clamp
    threshold_days = int(np.clip(raw_days, min_days, max_days))
    # 找到 clamp 后在 time_pts 中最接近的点
    idx = int(np.searchsorted(time_pts, threshold_days, side="left"))
    idx = min(idx, len(time_pts) - 1)

    preventable_ratio = round(float(conversion_ratio[idx]), 4)

    return {
        "threshold_days": threshold_days,
        "preventable_ratio": preventable_ratio,
        "method": method,
        "min_days": min_days,
        "max_days": max_days,
        "rationale": _make_rationale(method, threshold_days, preventable_ratio, min_days, max_days),
    }


def _make_rationale(
    method: str, days: int, ratio: float, min_days: int = 15, max_days: int = 90
) -> str:
    if method == "coverage60":
        return (
            f"累计覆盖法（60%目标）：{days}天内转化案件占总转化的{ratio*100:.0f}%。"
            f"在此时间前处理完毕，可覆盖绝大多数转化风险。"
            f"结合行政可行性约束[{min_days}天, {max_days}天]调整。"
        )
    elif method == "median_based":
        return (
            f"中位数基准法：以转化时间中位数的70%作为处理时效目标。"
            f"设定{days}天可在{days}天内覆盖{ratio*100:.0f}%的可预防转化。"
        )
    elif method == "p80":
        return (
            f"80%覆盖原则：设定{days}天为处理时效，"
            f"可覆盖{ratio*100:.0f}%的潜在可预防转化。"
        )
    return ""


# ══════════════════════════════════════════════════
#  4. 反事实推演
# ══════════════════════════════════════════════════

def counterfactual_impact(
    df: pd.DataFrame,
    thresholds: dict[str, int],
    efficacy: float = 0.5,
    bin_cols: list[str] | None = None,
    bin_uppers: list[int] | None = None,
) -> pd.DataFrame:
    """反事实推演：如果各领域按指定时效处理，可预防多少转化.

    保守假设：即使处理时效达标，也只有 efficacy (默认50%)的潜在可能转化
    能被实际避免（因为部分投诉的信访行为与处理速度无关）。

    Parameters
    ----------
    df : pd.DataFrame
        初次转化时间统计.csv 的 DataFrame
    thresholds : {领域名: threshold_days}
    efficacy : float
        处理有效系数 (0-1)，默认 0.5 为保守估计
    bin_cols : list[str] | None
        分桶列名。为 None 时自动检测。
    bin_uppers : list[int] | None
        各分桶上界天数。为 None 时自动检测。

    Returns
    -------
    pd.DataFrame with columns:
        领域, 转化信访事项数, 阈值(天), 超过阈值件数, 超过阈值占比,
        可预防件数(保守), 可预防占比, 说明
    """
    if bin_cols is None:
        bin_cols = CSV_BIN_COLS
        if BIN5_LABELS[0] in df.columns:
            bin_cols = BIN5_LABELS
    if bin_uppers is None:
        bin_uppers = TIME_BIN_UPPER
        if BIN5_LABELS[0] in df.columns:
            bin_uppers = BIN5_UPPER

    rows = []
    for _, row in df.iterrows():
        domain = str(row["领域"]).strip()
        total = int(row["转化信访事项数"])

        if domain not in thresholds or domain == "合计":
            continue

        t_days = thresholds[domain]
        counts = [int(row.get(c, 0)) for c in bin_cols]

        # 统计超过阈值 t_days 的转化件数
        # 对于每个分桶，如果该桶的下界 > t_days，则整个桶都超过
        # 如果 t_days 落在桶内，则按比例估算
        beyond = 0
        for i, c in enumerate(counts):
            if c == 0:
                continue
            # 该桶的天数范围: (prev_upper, bin_upper[i]]
            prev_upper = bin_uppers[i - 1] if i > 0 else 0
            if prev_upper >= t_days:
                beyond += c  # 整个桶都超过阈值
            elif bin_uppers[i] > t_days >= prev_upper:
                # 阈值落在这个桶内，按比例估算
                ratio_in_bucket = (bin_uppers[i] - t_days) / (bin_uppers[i] - prev_upper + 1)
                beyond += int(c * ratio_in_bucket)

        beyond_ratio = round(beyond / total, 4) if total > 0 else 0
        preventable = round(beyond * efficacy)
        preventable_ratio = round(preventable / total, 4) if total > 0 else 0

        rows.append({
            "领域": domain,
            "转化信访事项数": total,
            "阈值(天)": t_days,
            "超过阈值件数": beyond,
            "超过阈值占比": f"{beyond_ratio*100:.1f}%",
            f"可预防件数(η={efficacy})": preventable,
            f"可预防占比(η={efficacy})": f"{preventable_ratio*100:.1f}%",
            "说明": f"处理时效≤{t_days}天，保守估计可避免约{preventable}件转化",
        })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════
#  5. 汇总输出
# ══════════════════════════════════════════════════

def export_km_curve_data(
    km_results: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    """导出 KM 生存曲线数据到 CSV."""
    records = []
    for domain, km in km_results.items():
        for t, s, h in zip(
            km["time_points"], km["survival_probs"], km["hazard_rates"]
        ):
            records.append({
                "领域": domain,
                "时间(天)": t,
                "生存概率S(t)": s,
                "风险率h(t)": h,
            })
    pd.DataFrame(records).to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"  [OK] KM曲线数据已导出: {output_path}")


def export_threshold_results(
    results: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """导出各领域阈值分析结果."""
    df = pd.DataFrame(results)
    # 重排序使其更可读
    cols = [
        "领域", "总转化数", "平均转化天数",
        "最优阈值(天)", "理论可预防占比",
        "方法论", "alpha", "最终生存率S(t)",
    ]
    cols = [c for c in cols if c in df.columns]
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"  [OK] 阈值分析结果已导出: {output_path}")


def export_counterfactual(
    cf_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """导出反事实推演结果."""
    cf_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"  [OK] 反事实推演已导出: {output_path}")


def export_for_viz(
    km_results: dict[str, dict[str, Any]],
    threshold_results: list[dict[str, Any]],
    counterfactual_df: pd.DataFrame,
    output_path: Path,
    bin_labels: list[str] | None = None,
    bin_uppers: list[int] | None = None,
) -> None:
    """导出可视化脚本所需的 JSON 中间数据."""
    if bin_labels is None:
        bin_labels = TIME_BIN_LABELS
        if BIN5_LABELS[0] in str(counterfactual_df.columns):
            bin_labels = BIN5_LABELS
    if bin_uppers is None:
        bin_uppers = TIME_BIN_UPPER
        if BIN5_LABELS[0] in str(counterfactual_df.columns):
            bin_uppers = BIN5_UPPER

    km_serializable = {}
    for domain, km in km_results.items():
        km_serializable[domain] = {
            k: (v if not isinstance(v, np.ndarray) else v.tolist())
            for k, v in km.items()
        }

    package = {
        "km_curves": km_serializable,
        "thresholds": threshold_results,
        "counterfactual": counterfactual_df.to_dict(orient="records"),
        "time_bin_labels": bin_labels,
        "time_bin_uppers": bin_uppers,
        "bin_mode": BIN_MODE,
    }
    output_path.write_text(json.dumps(package, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [OK] 可视化数据已导出: {output_path}")


# ══════════════════════════════════════════════════
#  6. 主流程
# ══════════════════════════════════════════════════

def main() -> None:
    global BIN_MODE
    import sys as _sys

    # 允许命令行参数覆盖分桶模式
    if "--5day" in _sys.argv:
        BIN_MODE = "5day"
    elif "--csv" in _sys.argv:
        BIN_MODE = "csv"

    print("=" * 60)
    print(f"  黄金处理时效分析（{'5天颗粒度' if BIN_MODE == '5day' else '原始CSV分桶'}）")
    print("=" * 60)

    # Step 1: 读取数据
    print("\n[1/5] 读取数据...")
    if BIN_MODE == "5day":
        df = read_raw_bin5(min_prob=0.70, max_days=540)
        active_bin_cols = BIN5_LABELS
        active_bin_uppers = BIN5_UPPER
    else:
        df = read_conversion_csv()
        active_bin_cols = CSV_BIN_COLS
        active_bin_uppers = TIME_BIN_UPPER
    print(f"  读取 {len(df)} 个领域（含合计行）")
    detail = read_detail_data()
    if detail is not None:
        print(f"  明细数据可用: {detail.shape[0]} 条匹配对")
    else:
        print("  明细数据不可用，使用分桶聚合数据进行分析")

    # Step 2: KM 生存分析
    print("\n[2/5] KM 生存分析...")
    km_results = domain_km_analysis(df, bin_cols=active_bin_cols, time_uppers=active_bin_uppers)
    print(f"  完成 {len(km_results)} 个领域（含合计）的生存分析")

    # 打印概要 (对5天模式，找到最接近30/60天的索引)
    if BIN_MODE == "5day":
        # BIN5_UPPER: [5, 10, 15, 20, 25, 30, 35, ...]
        # 30天 = index 5, 60天 = index 11
        idx_30 = 5   # time=30
        idx_60 = 11  # time=60
    else:
        idx_30 = 3
        idx_60 = 4

    print("\n  ┌──────────────────┬────────┬──────────┬──────────┬──────────┐")
    print("  │ 领域             │ 转化数 │ 最终转化 │ 30天S(t) │ 60天S(t) │")
    print("  ├──────────────────┼────────┼──────────┼──────────┼──────────┤")
    for domain in sorted(km_results.keys()):
        km = km_results[domain]
        surv_30 = km["survival_probs"][idx_30] if len(km["survival_probs"]) > idx_30 else 1.0
        surv_60 = km["survival_probs"][idx_60] if len(km["survival_probs"]) > idx_60 else 1.0
        print(
            f"  │ {domain:>14} │ {km['总转化数']:>6} │"
            f" {1-km['final_survival']:>7.1%} │"
            f" {surv_30:>7.1%} │"
            f" {surv_60:>7.1%} │"
        )
    print("  └──────────────────┴────────┴──────────┴──────────┴──────────┘")

    # Step 3: 风险分析
    print("\n[3/5] 风险函数分析...")
    for domain in sorted(km_results.keys()):
        if domain == "合计":
            continue
        km = km_results[domain]
        hazard = np.array(km["hazard_rates"])
        peak_idx = int(np.argmax(hazard))
        peak_time = km["time_points"][peak_idx]
        peak_h = hazard[peak_idx]
        print(f"  {domain:>14}: 风险峰值在 {peak_time:>3}天 (h={peak_h:.4f})")

    # Step 4: 最优阈值搜索
    print("\n[4/5] 最优阈值搜索（累计覆盖法 coverage60，min=15天，max=90天）...")
    thresholds: dict[str, int] = {}
    threshold_results = []

    for domain in sorted(km_results.keys()):
        if domain == "合计":
            continue
        km = km_results[domain]
        opt = find_optimal_threshold(km, method="coverage60", min_days=15, max_days=90)
        thresholds[domain] = opt["threshold_days"]
        threshold_results.append({
            "领域": domain,
            "总转化数": km["总转化数"],
            "平均转化天数": km["平均转化天数"],
            "最优阈值(天)": opt["threshold_days"],
            "理论可预防占比": f"{opt['preventable_ratio']*100:.1f}%",
            "方法论": opt["method"],
            "min_days": opt["min_days"],
            "max_days": opt["max_days"],
            "最终生存率S(t)": km["final_survival"],
        })
        print(
            f"  {domain:>14}: 建议阈值={opt['threshold_days']:>3}天, "
            f"理论可预防={opt['preventable_ratio']*100:.0f}%"
        )

    # 合计行的阈值（作为全局参考）
    km_total = km_results.get("合计")
    if km_total:
        opt_total = find_optimal_threshold(km_total, method="coverage60", min_days=15, max_days=90)
        print(
            f"  {'【全局】':>14}: 建议阈值={opt_total['threshold_days']:>3}天, "
            f"理论可预防={opt_total['preventable_ratio']*100:.0f}%"
        )

    # Step 5: 反事实推演（保守估计）
    print("\n[5/5] 反事实推演（η=0.5 保守估计）...")
    cf_df = counterfactual_impact(
        df, thresholds, efficacy=0.5,
        bin_cols=active_bin_cols, bin_uppers=active_bin_uppers,
    )
    print(cf_df.to_string(index=False))
    total_preventable = cf_df["可预防件数(η=0.5)"].sum()
    total_converted = cf_df["转化信访事项数"].sum()
    print(
        f"\n  >>> 总体效果: 可预防 {total_preventable}/{total_converted} 件转化"
        f" ({total_preventable/total_converted*100:.1f}%)"
    )

    # 导出结果
    print("\n  导出结果...")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    export_km_curve_data(km_results, REPORT_DIR / "黄金处理时效_KM曲线数据.csv")
    export_threshold_results(
        threshold_results, REPORT_DIR / "黄金处理时效_阈值分析.csv"
    )
    export_counterfactual(cf_df, REPORT_DIR / "黄金处理时效_反事实推演.csv")

    # 导出可视化用 JSON
    export_for_viz(
        km_results,
        threshold_results,
        cf_df,
        REPORT_DIR / "黄金处理时效_viz_data.json",
        bin_labels=active_bin_cols,
        bin_uppers=active_bin_uppers,
    )

    # 总体结论
    print("\n" + "=" * 60)
    print("  分析完成！")
    print("=" * 60)
    print(f"\n  全局参考处理时效: {opt_total['threshold_days']}天")
    print(f"  保守估计可预防转化: {total_preventable}件")
    print(f"  占已转化总数: {total_preventable/total_converted*100:.1f}%")
    print(f"\n  详细结果文件:")
    print(f"    - 完整报告/黄金处理时效_KM曲线数据.csv")
    print(f"    - 完整报告/黄金处理时效_阈值分析.csv")
    print(f"    - 完整报告/黄金处理时效_反事实推演.csv")
    print(f"    - 完整报告/黄金处理时效_viz_data.json")
    print(f"\n  请运行 code/11_golden_time_viz.py 生成可视化报告")


if __name__ == "__main__":
    main()
