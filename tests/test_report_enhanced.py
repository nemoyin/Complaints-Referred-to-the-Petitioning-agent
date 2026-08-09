"""Integration tests for enhanced report generation."""
import pytest
import pandas as pd
import numpy as np
from webapp.reports import (
    _add_domain_column,
    _table_1_conversion_rate,
    _table_2_time_to_petition,
    _table_3_complaint_counts,
    _table_5_top_keywords,
    _table_7_resolution_rate,
)


@pytest.fixture
def sample_df():
    """Create a sample inference results DataFrame."""
    data = {
        "pair_id": [f"p{i}" for i in range(10)],
        "complaint_id": [f"C{i}" for i in range(10)],
        "petition_id": [f"P{i}" for i in range(10)],
        "entity_similarity": np.random.uniform(0.5, 1.0, 10),
        "demand_similarity": np.random.uniform(0.3, 1.0, 10),
        "event_similarity": np.random.uniform(0.5, 1.0, 10),
        "match_probability": np.random.uniform(0.3, 1.0, 10),
        "predicted_match": [1, 1, 1, 1, 1, 1, 0, 0, 1, 1],
        "risk_level": ["高风险", "中风险", "高风险", "低风险", "中风险", "高风险", "低风险", "低风险", "高风险", "中风险"],
        "petition_category": [
            "城乡建设_住房保障与房地产_房地产开发管理",
            "劳动和社会保障_工资福利_工资发放",
            "市场监管_市场秩序_网络商品交易及服务",
            "卫生健康_医疗服务_医疗纠纷",
            "城乡建设_住房保障与房地产_房屋质量",
            "劳动和社会保障_工资福利_社保缴纳",
            "市场监管_消费维权",
            "城乡建设_物业管理",
            "政法_法律服务_律师",
            "金融监管_银行服务",
        ],
        "complaint_text": [
            "开发商延期交房两年，房子质量有问题",
            "公司拖欠工资不给，社保也不交",
            "网购商品质量问题商家不给退货",
            "医院误诊导致病情加重",
            "房屋漏水开发商不管",
            "加班不给加班费还威胁辞退",
            "预付卡消费商家跑路了",
            "物业管理混乱收费不合理",
            "律师收费不透明服务不到位",
            "银行贷款利率欺诈",
        ],
        "days_diff": [120, 60, 30, 90, 180, 45, 300, 200, 150, 80],
        "complaint_satisfaction_attitude": ["满意", "满意", "不满意", "满意", "不满意", "满意", "不满意", "满意", "不满意", "满意"],
        "complaint_satisfaction_result": ["满意", "满意", "不满意", "满意", "不满意", "满意", "不满意", "不满意", "不满意", "满意"],
    }
    return pd.DataFrame(data)


class TestTable1ConversionRate:
    def test_has_required_columns(self, sample_df):
        rows = _table_1_conversion_rate(sample_df)
        assert len(rows) > 0
        for row in rows:
            assert "投诉类型" in row
            assert "投诉事项数" in row
            assert "转化信访事项数" in row
            assert "转化率" in row
            assert "占比" in row

    def test_includes_percentages(self, sample_df):
        rows = _table_1_conversion_rate(sample_df)
        for row in rows:
            assert "%" in str(row["转化率"]) or row["转化率"] == "0.0%"
            assert "%" in str(row["占比"])


class TestTable2TimeToPetition:
    def test_has_time_bins(self, sample_df):
        rows = _table_2_time_to_petition(sample_df)
        if rows:
            row = rows[0]
            assert "转化天数中位数" in row
            assert "≤5天" in row or "6~10天" in row


class TestTable3ComplaintCounts:
    def test_counts_structure(self, sample_df):
        rows = _table_3_complaint_counts(sample_df)
        if rows:
            row = rows[0]
            assert "平均投诉次数" in row


class TestTable5Keywords:
    def test_returns_keywords(self, sample_df):
        rows = _table_5_top_keywords(sample_df)
        assert len(rows) > 0
        for row in rows:
            assert "诉求类型" in row
            assert "高频词" in row


class TestTable7Resolution:
    def test_has_resolution_rate(self, sample_df):
        rows = _table_7_resolution_rate(sample_df)
        assert len(rows) > 0
        for row in rows:
            assert "一次性化解率" in row
            assert "%" in str(row["一次性化解率"])


class TestAddDomainColumn:
    def test_adds_domain(self, sample_df):
        df = _add_domain_column(sample_df)
        assert "诉求类型" in df.columns
        # Check some known classifications
        housing_rows = df[df["petition_category"] == "城乡建设_住房保障与房地产_房地产开发管理"]
        assert (housing_rows["诉求类型"] == "房地产市场").all()
