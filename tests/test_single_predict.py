"""Tests for single_predict module."""
import pytest
from webapp.single_predict import predict_from_text, _classify_from_text


class TestClassifyFromText:
    def test_commercial(self):
        assert _classify_from_text("网购商品质量问题商家不给退货退款") == "商品与服务类消费"

    def test_salary(self):
        assert _classify_from_text("公司拖欠三个月工资不给，社保也没有缴纳") == "工资福利"

    def test_medical(self):
        assert _classify_from_text("医疗事故导致病人健康恶化，要求卫生部门介入") == "医疗服务"

    def test_real_estate(self):
        assert _classify_from_text("房地产开发公司延期交房，房屋质量有严重问题物业不管") == "房地产市场"

    def test_unknown(self):
        assert _classify_from_text("这是一段没有明显特征的文本") == "其他"


class TestPredict:
    def test_valid_input(self):
        r = predict_from_text("在淘宝买了一个手机，质量有问题，商家不给退钱，已经拖了三个月了")
        assert "probability" in r
        assert 0 <= r["probability"] <= 1
        assert r["risk_level"] in ("高风险", "中风险", "低风险", "无法判定")
        assert r["domain"] is not None

    def test_empty_input(self):
        r = predict_from_text("")
        assert r["probability"] == 0.0
        assert r["risk_level"] == "无法判定"

    def test_short_input(self):
        r = predict_from_text("投诉")
        assert r["probability"] >= 0

    def test_salary_complaint(self):
        r = predict_from_text(
            "公司拖欠工资三个月了，社保也没有交，劳动合同也没有签，"
            "还威胁说再投诉就开除。希望政府部门管管。"
        )
        assert r["domain"] in ("工资福利", "其他")
        # Should have higher probability due to risk keywords
        assert r["probability"] > 0

    def test_returns_factors(self):
        r = predict_from_text("医院手术失败导致后遗症，要求赔偿医疗费和误工费")
        assert "factors" in r
        assert "domain_rate" in r["factors"]
        assert "entity_score" in r["factors"]
        assert "keyword_score" in r["factors"]
