"""
Step 6+7: 用TF-IDF特征重新训练XGBoost + 全量推理（合并版）
- 基于05_feature_matrix_all.csv（TF-IDF特征的178K候选对）
- 从原始标注中合并400条标签
- 训练新模型 + 全量推理 + 输出结果
"""
import pandas as pd
import numpy as np
import os, pickle, json, time, sys

sys.stdout.reconfigure(encoding='utf-8') if hasattr(sys.stdout, 'reconfigure') else None

DATA_DIR = r"E:\mysql\专项数据分析\投诉转信访0620"
OUTPUT_DIR = os.path.join(DATA_DIR, "data")
MODEL_DIR = os.path.join(DATA_DIR, "models")
FEATURE_COLS = ['entity_similarity', 'demand_similarity', 'event_similarity']

t0 = time.time()
print("=" * 60)
print("Step 6+7: 重新训练模型(TF-IDF特征) + 全量推理")
print("=" * 60)

# 1. 加载全量特征矩阵
print("\n[1/6] 加载特征矩阵...")
feat = pd.read_csv(os.path.join(OUTPUT_DIR, '05_feature_matrix_all.csv'))
print(f"  全量候选对: {len(feat):,}")

# 2. 合并标签
print("\n[2/6] 合并标注数据...")
orig = pd.read_csv(os.path.join(OUTPUT_DIR, '05_feature_matrix.csv'))
orig['label'] = pd.to_numeric(orig['label'], errors='coerce')
labeled_orig = orig[orig['label'].notna() & (orig['label'] >= 0) & (orig['label'] <= 1)]
print(f"  原始有标注: {len(labeled_orig)}")

label_map = labeled_orig.set_index('pair_id')['label'].astype(int).to_dict()
feat['label'] = feat['pair_id'].map(label_map)
labeled = feat[feat['label'].notna()].copy()
labeled['label'] = labeled['label'].astype(int)
print(f"  合并后标注: {len(labeled)} (正样本: {(labeled['label']==1).sum()}, 负样本: {(labeled['label']==0).sum()})")

# 3. 训练XGBoost
print("\n[3/6] 训练XGBoost模型...")
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, roc_auc_score, precision_recall_curve,
                             confusion_matrix, precision_score, recall_score, f1_score)

X_labeled = labeled[FEATURE_COLS].values
y_labeled = labeled['label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X_labeled, y_labeled, test_size=0.2, random_state=42, stratify=y_labeled
)
print(f"  训练集: {len(X_train)}, 测试集: {len(X_test)}")

# 自动scale_pos_weight处理不平衡
n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
spw = n_neg / n_pos if n_pos > 0 else 1

model = xgb.XGBClassifier(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=spw, eval_metric='logloss',
    random_state=42, use_label_encoder=False,
)
model.fit(X_train, y_train)

# 评估
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]
auc_test = roc_auc_score(y_test, y_proba)
print(f"  AUC (测试集): {auc_test:.4f}")
print(f"  分类报告:\n{classification_report(y_test, y_pred, target_names=['不匹配', '匹配'])}")

# 最优阈值搜索
precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
best_th = 0.5
best_f1 = 0
for p, r, t in zip(precisions, recalls, thresholds):
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
    if f1 > best_f1 and p >= 0.7:
        best_f1 = f1
        best_th = t

print(f"\n  最优阈值: {best_th:.4f} (F1={best_f1:.4f})")

# 特征重要性
imp = model.feature_importances_
print(f"\n  特征重要性:")
for col, im in zip(FEATURE_COLS, imp):
    print(f"    {col}: {im:.4f}")

# 4. 全量推理
print("\n[4/6] 全量推理...")
X_all = feat[FEATURE_COLS].values
proba_all = model.predict_proba(X_all)[:, 1]

feat['match_probability'] = proba_all
feat['predicted_match'] = (proba_all >= best_th).astype(int)
feat['risk_level'] = pd.cut(proba_all, bins=[-0.01, 0.3, 0.7, 1.01],
                            labels=['低风险', '中风险', '高风险'])

n_matched = feat['predicted_match'].sum()
print(f"  预测匹配: {n_matched:,} ({n_matched/len(feat)*100:.1f}%)")
for level in ['高风险', '中风险', '低风险']:
    count = (feat['risk_level'] == level).sum()
    print(f"    {level}: {count:,} ({count/len(feat)*100:.1f}%)")

# 5. 合并详情
print("\n[5/6] 合并原始详情...")
pairs = pd.read_csv(os.path.join(OUTPUT_DIR, '03_candidate_pairs_all.csv'))
merge_cols = ['pair_id', 'complaint_text', 'complaint_satisfaction_attitude',
              'complaint_satisfaction_result', 'complaint_dept', 'complaint_time',
              'petition_title', 'petition_summary', 'petition_content',
              'petition_category', 'petition_system', 'petition_purpose',
              'petition_name', 'petition_time',
              'match_type', 'company_match', 'address_match', 'days_diff']

merged = feat.merge(pairs[merge_cols], on='pair_id', how='left')
print(f"  合并完成: {len(merged):,} 行")

# 6. 保存结果
print("\n[6/6] 保存结果...")

# 6a. 保存模型
model_path = os.path.join(MODEL_DIR, 'xgboost_tfidf_matcher.pkl')
with open(model_path, 'wb') as f:
    pickle.dump(model, f)
print(f"  模型: {model_path}")

# 6b. 保存配置
config = {
    'feature_cols': FEATURE_COLS, 'threshold': float(best_th),
    'feature_importance': [float(x) for x in imp],
    'description': 'TF-IDF特征训练的XGBoost (非BERT)',
    'demand_mean': float(feat['demand_similarity'].mean()),
    'event_mean': float(feat['event_similarity'].mean()),
}
config_path = os.path.join(MODEL_DIR, 'feature_config_tfidf.json')
with open(config_path, 'w', encoding='utf-8') as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

# 6c. 全量结果
result_path = os.path.join(OUTPUT_DIR, '07_full_matching_results.csv')
merged.to_csv(result_path, index=False, encoding='utf-8-sig')
print(f"  全量结果: {result_path} ({len(merged):,} 行)")

# 6d. 匹配对
matched = merged[merged['predicted_match'] == 1].sort_values('match_probability', ascending=False)
matched_path = os.path.join(OUTPUT_DIR, '07_matched_pairs.csv')
matched.to_csv(matched_path, index=False, encoding='utf-8-sig')
print(f"  匹配对: {matched_path} ({len(matched):,} 行)")

# 6e. 高置信
high_conf = merged[merged['match_probability'] >= 0.9]
high_path = os.path.join(OUTPUT_DIR, '07_high_confidence_matches.csv')
high_conf.to_csv(high_path, index=False, encoding='utf-8-sig')
print(f"  高置信: {high_path} ({len(high_conf):,} 行)")

# 6f. 摘要
summary = {
    'total_candidates': len(merged),
    'predicted_matches': int(merged['predicted_match'].sum()),
    'high_risk': int((merged['risk_level'] == '高风险').sum()),
    'mid_risk': int((merged['risk_level'] == '中风险').sum()),
    'low_risk': int((merged['risk_level'] == '低风险').sum()),
    'unique_complaints_matched': int(merged[merged['predicted_match']==1]['complaint_id'].nunique()),
    'unique_petitions_matched': int(merged[merged['predicted_match']==1]['petition_id'].nunique()),
    'threshold': float(best_th),
    'model_auc': float(auc_test),
    'feature_method': 'TF-IDF (jieba)',
}
summary_path = os.path.join(OUTPUT_DIR, '07_inference_summary.json')
with open(summary_path, 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

elapsed = time.time() - t0
print(f"\n完成！总耗时: {elapsed:.0f}秒")
print(f"  AUC: {auc_test:.4f} | 预测匹配: {n_matched:,} | 高风险: {summary['high_risk']:,}")
