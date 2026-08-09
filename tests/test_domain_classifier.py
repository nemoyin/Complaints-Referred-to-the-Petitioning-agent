"""Tests for domain_classifier module."""
import pytest
from webapp.domain_classifier import (
    classify_domain,
    classify_level,
    classify_level_from_title,
    get_domain_list,
    get_domain_order,
    bin_days_diff,
    bin_ages,
    bin_complaint_counts,
    extract_age_from_birthday,
    extract_age_from_id_card,
)
import pandas as pd
import numpy as np


class TestClassifyDomain:
    def test_known_domains(self):
        assert classify_domain("城乡建设_住房保障与房地产_房地产开发管理") == "房地产市场"
        assert classify_domain("劳动和社会保障_工资福利_工资发放") == "工资福利"
        assert classify_domain("市场监管_市场秩序_网络商品交易及服务") == "商品与服务类消费"
        assert classify_domain("卫生健康_医疗服务_医疗纠纷") == "医疗服务"
        assert classify_domain("政法_法律服务_律师") == "法律服务"

    def test_unknown_fallback(self):
        assert classify_domain("") == "其他"
        assert classify_domain("未知分类_未知子类") == "其他"
        assert classify_domain(None) == "其他"

    def test_financial_domain(self):
        assert classify_domain("金融监管_银行服务_投诉") == "金融服务"
        assert classify_domain("市场监管_证券期货_违规") == "金融服务"


class TestClassifyLevel:
    def test_national(self):
        assert classify_level("国家信访局") == "国家级"

    def test_provincial(self):
        assert classify_level("四川省信访局") == "省级"

    def test_municipal(self):
        assert classify_level("成都市人民政府") == "市级"

    def test_district(self):
        assert classify_level("成都市锦江区信访局") == "区级"

    def test_from_title(self):
        assert classify_level_from_title("[国家信访局网上信访-求决] 关于XX的信访") == "国家级"
        assert classify_level_from_title("[省长信箱] 投诉") == "省级"
        assert classify_level_from_title("[市平台网上信访-求决] 反映") == "市级"


class TestBinning:
    def test_days_diff(self):
        days = pd.Series([3, 8, 20, 50, 100, 200, 400])
        binned = bin_days_diff(days)
        assert "≤5天" in binned.values
        assert ">360天" in binned.values

    def test_ages(self):
        ages = pd.Series([15, 25, 35, 55, 75, np.nan])
        binned = bin_ages(ages)
        assert "17岁以下" in binned.values
        assert "71岁以上" in binned.values

    def test_complaint_counts(self):
        counts = pd.Series([1, 3, 8, 20, 60])
        binned = bin_complaint_counts(counts)
        assert "1次" in binned.values
        assert "50次以上" in binned.values


class TestAgeExtraction:
    def test_from_birthday(self):
        age = extract_age_from_birthday("1990-05-15", reference_year=2026)
        assert age == 36

    def test_from_birthday_none(self):
        assert extract_age_from_birthday(None) is None
        assert extract_age_from_birthday(float('nan')) is None

    def test_from_id_card(self):
        age = extract_age_from_id_card("510101199005151234", reference_year=2026)
        assert age == 36

    def test_from_id_card_short(self):
        assert extract_age_from_id_card("123") is None


class TestConfig:
    def test_domain_list(self):
        domains = get_domain_list()
        assert "商品与服务类消费" in domains
        assert "工资福利" in domains
        assert "其他" in domains
        assert len(domains) == 8

    def test_domain_order(self):
        order = get_domain_order()
        assert order["其他"] > order["商品与服务类消费"]  # 其他 should be last
