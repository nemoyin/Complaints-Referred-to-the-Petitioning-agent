"""
Step 7: 全量推理
- 加载训练好的XGBoost模型
- 对全量候选对进行推理
- 输出最终匹配结果
"""

import pandas as pd
import numpy as np
import os
import pickle
import json
import time

# ============================================================
# 配置
# ============================================================
DATA_DIR = r"E:\mysql\专项数据分析\投诉转信访0620"
OUTPUT_DIR = os.path.join(DATA_DIR, "data")
MODEL_DIR = os.path.join(DATA_DIR, "models")

FEATURE_COLS = ['entity_similarity', 'demand_similarity', 'event_similarity']


def load_model():
    """加载训练好的模型和配置"""
    model_path = os.path.join(MODEL_DIR, 'xgboost_matcher.pkl')
    config_path = os.path.join(MODEL_DIR, 'feature_config.json')

    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    threshold = config.get('threshold', 0.5)
    print(f"模型已加载, 阈值: {threshold:.4f}")
    return model, threshold, config


def load_feature_matrix():
    """加载特征矩阵"""
    feature_path = os.path.join(OUTPUT_DIR, '05_feature_matrix.csv')
    df = pd.read_csv(feature_path)
    print(f"特征矩阵: {len(df):,} 条")
    return df


def load_candidate_pairs():
    """加载候选对原始信息（用于输出详细匹配结果）"""
    csv_path = os.path.join(OUTPUT_DIR, '03_candidate_pairs.csv')
    df = pd.read_csv(csv_path)
    return df


def run_inference(feature_df, model, threshold):
    """全量推理"""
    print("\n--- 全量推理 ---")

    X = feature_df[FEATURE_COLS].values
    proba = model.predict_proba(X)[:, 1]  # 匹配概率

    feature_df['match_probability'] = proba
    feature_df['predicted_match'] = (proba >= threshold).astype(int)

    # 风险分级
    feature_df['risk_level'] = pd.cut(
        proba,
        bins=[-0.01, 0.3, 0.7, 1.01],
        labels=['低风险', '中风险', '高风险']
    )

    n_matched = feature_df['predicted_match'].sum()
    print(f"  全量候选对: {len(feature_df):,}")
    print(f"  预测匹配: {n_matched:,} ({n_matched/len(feature_df)*100:.1f}%)")
    print(f"\n  风险分布:")
    for level in ['高风险', '中风险', '低风险']:
        count = (feature_df['risk_level'] == level).sum()
        print(f"    {level}: {count:,} ({count/len(feature_df)*100:.1f}%)")

    return feature_df


def merge_with_original(feature_df, pairs_df):
    """合并推理结果与原始候选对详情"""
    print("\n--- 合并详情 ---")

    # 基于 common 列合并
    merged = feature_df.merge(
        pairs_df[['pair_id', 'complaint_text', 'complaint_satisfaction_attitude',
                   'complaint_satisfaction_result', 'complaint_dept', 'complaint_time',
                   'petition_title', 'petition_summary', 'petition_content',
                   'petition_category', 'petition_system', 'petition_purpose',
                   'petition_name', 'petition_time',
                   'match_type', 'company_match', 'address_match', 'days_diff']],
        on='pair_id',
        how='left'
    )
    return merged


def save_results(merged_df):
    """保存最终匹配结果"""
    # 全量结果
    result_path = os.path.join(OUTPUT_DIR, '07_full_matching_results.csv')
    merged_df.to_csv(result_path, index=False, encoding='utf-8-sig')
    print(f"\n全量结果: {result_path} ({len(merged_df):,} 行)")

    # 仅匹配对
    matched = merged_df[merged_df['predicted_match'] == 1].sort_values(
        'match_probability', ascending=False
    )
    matched_path = os.path.join(OUTPUT_DIR, '07_matched_pairs.csv')
    matched.to_csv(matched_path, index=False, encoding='utf-8-sig')
    print(f"匹配结果: {matched_path} ({len(matched):,} 行)")

    # 高置信匹配
    high_conf = merged_df[merged_df['match_probability'] >= 0.9]
    high_path = os.path.join(OUTPUT_DIR, '07_high_confidence_matches.csv')
    high_conf.to_csv(high_path, index=False, encoding='utf-8-sig')
    print(f"高置信匹配(≥0.9): {high_path} ({len(high_conf):,} 行)")

    # 统计摘要
    summary = {
        'total_candidates': len(merged_df),
        'predicted_matches': int(merged_df['predicted_match'].sum()),
        'high_risk': int((merged_df['risk_level'] == '高风险').sum()),
        'mid_risk': int((merged_df['risk_level'] == '中风险').sum()),
        'low_risk': int((merged_df['risk_level'] == '低风险').sum()),
        'unique_complaints_matched': merged_df[merged_df['predicted_match']==1]['complaint_id'].nunique(),
        'unique_petitions_matched': merged_df[merged_df['predicted_match']==1]['petition_id'].nunique(),
        'threshold_used': float(merged_df['match_probability'].iloc[0]) if len(merged_df) > 0 else 0,  # placeholder
    }
    summary_path = os.path.join(OUTPUT_DIR, '07_inference_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"推理摘要: {summary_path}")


def main():
    t0 = time.time()
    print("=" * 60)
    print("投诉转信访分析 - Step 7: 全量推理")
    print("=" * 60)

    model, threshold, config = load_model()
    feature_df = load_feature_matrix()
    pairs_df = load_candidate_pairs()

    # 推理
    feature_df = run_inference(feature_df, model, threshold)

    # 合并
    merged = merge_with_original(feature_df, pairs_df)

    # 保存
    save_results(merged)

    elapsed = time.time() - t0
    print(f"\nStep 7 完成！耗时: {elapsed:.0f}秒")


if __name__ == "__main__":
    main()
