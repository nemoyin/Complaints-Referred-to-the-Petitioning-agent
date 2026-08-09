"""
黄金处理时效分析 — 单元测试

测试覆盖:
  1. KM 生存分析函数（从分桶数据计算）
  2. 风险率计算
  3. 最优阈值搜索
  4. 反事实推演
  5. 数据读取
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# 确保能找到 code 模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = PROJECT_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import importlib.util
spec = importlib.util.spec_from_file_location(
    "golden_time_analysis", str(CODE_DIR / "11_golden_time_analysis.py")
)
gta = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gta)

CSV_BIN_COLS = gta.CSV_BIN_COLS
TIME_BIN_LABELS = gta.TIME_BIN_LABELS
TIME_BIN_UPPER = gta.TIME_BIN_UPPER
compute_km_survival = gta.compute_km_survival
counterfactual_impact = gta.counterfactual_impact
domain_km_analysis = gta.domain_km_analysis
find_optimal_threshold = gta.find_optimal_threshold
read_conversion_csv = gta.read_conversion_csv


# ══════════════════════════════════════════════════
#  辅助函数：构建测试用分桶数据
# ══════════════════════════════════════════════════

def make_test_df() -> pd.DataFrame:
    """构造一个测试用 DataFrame，模拟 CSV 格式."""
    data = {
        "领域": ["合计", "服务类消费", "律师服务"],
        "转化信访事项数": [100, 60, 40],
        "平均转化时间(天)": [50.0, 40.0, 65.0],
    }
    # 分桶数据（模拟）
    # 合计 100 件: 5, 5, 10, 15, 20, 10, 10, 10, 15
    # 服务类消费 60 件: 4, 3, 7, 9, 12, 6, 6, 6, 7
    # 律师服务 40 件: 1, 2, 3, 6, 8, 4, 4, 4, 8
    for col, vals in [
        ("<=5", [5, 4, 1]),
        ("6~10", [5, 3, 2]),
        ("11~15", [10, 7, 3]),
        ("16~30", [15, 9, 6]),
        ("31~60", [20, 12, 8]),
        ("61~90", [10, 6, 4]),
        ("91~180", [10, 6, 4]),
        ("181~360", [10, 6, 4]),
        (">360", [15, 7, 8]),
    ]:
        data[col] = vals

    return pd.DataFrame(data)


# ══════════════════════════════════════════════════
#  测试数据读取
# ══════════════════════════════════════════════════

class TestDataLoading:
    def test_csv_exists(self):
        """CSV 文件必须存在."""
        csv_path = PROJECT_ROOT / "完整报告" / "初次转化时间统计.csv"
        assert csv_path.exists(), f"CSV 文件不存在: {csv_path}"

    def test_csv_readable(self):
        """CSV 可读取且包含关键列."""
        df = read_conversion_csv()
        assert "领域" in df.columns, "缺少 '领域' 列"
        assert "转化信访事项数" in df.columns
        assert "合计" in df["领域"].values, "缺少合计行"
        # 检查分桶列
        for col in CSV_BIN_COLS:
            assert col in df.columns, f"缺少分桶列: {col}"

    def test_csv_totals_consistent(self):
        """各分桶之和应等于总转化数."""
        df = read_conversion_csv()
        for _, row in df.iterrows():
            total = int(row["转化信访事项数"])
            bin_sum = sum(int(row.get(c, 0)) for c in CSV_BIN_COLS)
            assert bin_sum == total, (
                f"{row['领域']}: 分桶和={bin_sum} ≠ 总转化数={total}"
            )


# ══════════════════════════════════════════════════
#  测试 KM 生存分析
# ══════════════════════════════════════════════════

class TestSurvivalAnalysis:
    def test_compute_km_survival_basic(self):
        """测试基本 KM 生存函数计算."""
        counts = np.array([10, 10, 10, 10, 10, 10, 10, 10, 10], dtype=float)
        result = compute_km_survival(counts, 100)

        assert len(result["time_points"]) == len(TIME_BIN_LABELS)
        assert len(result["survival_probs"]) == len(TIME_BIN_LABELS)
        assert len(result["hazard_rates"]) == len(TIME_BIN_LABELS)

        # S(t) 应单调递减
        for i in range(1, len(result["survival_probs"])):
            assert result["survival_probs"][i] <= result["survival_probs"][i - 1] + 1e-10

        # S(0) 应接近 1.0
        assert abs(result["survival_probs"][0] - 0.9) < 1e-6

    def test_km_survival_monotonic(self):
        """对所有领域，生存函数应单调递减."""
        df = read_conversion_csv()
        results = domain_km_analysis(df)
        for domain, km in results.items():
            probs = km["survival_probs"]
            for i in range(1, len(probs)):
                assert probs[i] <= probs[i - 1] + 1e-10, (
                    f"{domain}: S({km['time_points'][i]}) > S({km['time_points'][i-1]})"
                )

    def test_hazard_rates_non_negative(self):
        """风险率不应为负数."""
        df = read_conversion_csv()
        results = domain_km_analysis(df)
        for domain, km in results.items():
            for h in km["hazard_rates"]:
                assert h >= 0, f"{domain}: 风险率为负: {h}"

    def test_30day_survival_known(self):
        """验证已知的 30 天生存概率."""
        df = read_conversion_csv()
        results = domain_km_analysis(df)
        total = results.get("合计")
        assert total is not None
        # 合计行: 30天累计转化 459/1296 → S(30)=1-459/1296=0.646
        surv_30 = total["survival_probs"][3]  # index 3 = <=30天的桶
        expected = 1.0 - 459 / 1296
        assert abs(surv_30 - expected) < 0.01, (
            f"30天生存概率: {surv_30:.4f} ≠ 预期 {expected:.4f}"
        )

    def test_domain_km_summary(self):
        """验证 domain_km_analysis 返回所有领域."""
        df = read_conversion_csv()
        results = domain_km_analysis(df)
        domain_names = set(df[df["领域"] != "合计"]["领域"].str.strip())
        result_names = set(k for k in results.keys() if k != "合计")
        assert domain_names == result_names, (
            f"缺少领域: {domain_names - result_names}"
        )


# ══════════════════════════════════════════════════
#  测试最优阈值搜索
# ══════════════════════════════════════════════════

class TestThresholdSearch:
    def test_coverage60_gives_reasonable_threshold(self):
        """coverage60 方法应给出 [15, 90] 范围内的阈值."""
        df = read_conversion_csv()
        results = domain_km_analysis(df)
        for domain, km in results.items():
            if domain == "合计":
                continue
            opt = find_optimal_threshold(km, method="coverage60", min_days=15, max_days=90)
            assert 15 <= opt["threshold_days"] <= 90, (
                f"{domain}: 阈值 {opt['threshold_days']} 不在 [15, 90] 范围内"
            )
            assert 0 <= opt["preventable_ratio"] <= 1.0

    def test_threshold_boundaries(self):
        """测试阈值边界约束有效."""
        # 构造一个快速转化的领域
        df_test = make_test_df()
        results = domain_km_analysis(df_test)

        # "服务类消费" 应该有一个合理的阈值
        km = results.get("服务类消费")
        assert km is not None

        opt = find_optimal_threshold(km, method="coverage60", min_days=15, max_days=90)
        assert 15 <= opt["threshold_days"] <= 90

    def test_threshold_methods_consistent(self):
        """不同方法应产生一致的排序（快的领域阈值低）. """
        df = read_conversion_csv()
        results = domain_km_analysis(df)

        # 律师服务（快速转化）的阈值应 <= 建筑市场监督（慢速转化）
        lawyer = results.get("律师服务")
        construction = results.get("建筑市场监督管理")
        if lawyer and construction:
            opt_lawyer = find_optimal_threshold(lawyer, method="coverage60")
            opt_constr = find_optimal_threshold(construction, method="coverage60")
            assert (
                opt_lawyer["threshold_days"] <= opt_constr["threshold_days"]
            ), "律师服务阈值应小于或等于建筑市场监督"


# ══════════════════════════════════════════════════
#  测试反事实推演
# ══════════════════════════════════════════════════

class TestCounterfactual:
    def test_counterfactual_output_structure(self):
        """反事实推演结果应包含关键列."""
        df = read_conversion_csv()
        results = domain_km_analysis(df)
        thresholds = {}
        for domain, km in results.items():
            if domain == "合计":
                continue
            opt = find_optimal_threshold(km, method="coverage60")
            thresholds[domain] = opt["threshold_days"]

        cf = counterfactual_impact(df, thresholds, efficacy=0.5)
        assert len(cf) > 0
        assert "领域" in cf.columns
        assert "可预防件数(η=0.5)" in cf.columns
        assert "可预防占比(η=0.5)" in cf.columns

        # 可预防件数不应为负
        assert (cf["可预防件数(η=0.5)"] >= 0).all()

    def test_counterfactual_zero_efficacy(self):
        """efficacy=0 时，可预防件数应为 0."""
        df = read_conversion_csv()
        results = domain_km_analysis(df)
        thresholds = {
            d: 30
            for d in results
            if d != "合计"
        }
        cf = counterfactual_impact(df, thresholds, efficacy=0.0)
        assert cf["可预防件数(η=0.0)"].sum() == 0

    def test_counterfactual_total_reasonable(self):
        """反事实推演的预防总数不应超过总转化数."""
        df = read_conversion_csv()
        results = domain_km_analysis(df)
        thresholds = {}
        for domain, km in results.items():
            if domain == "合计":
                continue
            opt = find_optimal_threshold(km, method="coverage60")
            thresholds[domain] = opt["threshold_days"]

        cf = counterfactual_impact(df, thresholds, efficacy=0.5)
        total_converted = cf["转化信访事项数"].sum()
        total_preventable = cf["可预防件数(η=0.5)"].sum()
        assert total_preventable <= total_converted, "预防数不应超过总转化数"


# ══════════════════════════════════════════════════
#  测试边界与异常情况
# ══════════════════════════════════════════════════

class TestEdgeCases:
    def test_single_bin_nonzero(self):
        """仅一个分桶有值的情况."""
        counts = np.zeros(len(TIME_BIN_LABELS), dtype=float)
        counts[0] = 100
        result = compute_km_survival(counts, 100)
        assert abs(result["survival_probs"][0] - 0.0) < 1e-6
        assert result["final_survival"] == 0.0

    def test_zero_events(self):
        """没有转化事件的情况."""
        counts = np.zeros(len(TIME_BIN_LABELS), dtype=float)
        result = compute_km_survival(counts, 100)
        assert abs(result["survival_probs"][-1] - 1.0) < 1e-6

    def test_all_events_first_bin(self):
        """所有事件都在第一个分桶."""
        counts = np.zeros(len(TIME_BIN_LABELS), dtype=float)
        counts[0] = 50
        result = compute_km_survival(counts, 50)
        assert result["hazard_rates"][0] == 1.0

    def test_missing_domain_in_counterfactual(self):
        """反事实推演中缺少某个领域时不应崩溃."""
        df = read_conversion_csv()
        thresholds = {"不存在的领域": 30}
        cf = counterfactual_impact(df, thresholds, efficacy=0.5)
        assert len(cf) == 0  # 没有匹配的领域
