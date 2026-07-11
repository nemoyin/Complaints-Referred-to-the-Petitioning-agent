"""
Step 10: 全量推理 v2（改进实体提取 + 扩时间窗 + BERT 特征）
- 读取新 Step 3 输出的 387,720 候选对
- 新增对仅 BERT 编码必要文本（~26K）
- 合并旧特征 + 新特征
- 用现有 XGBoost 模型推理
- 输出先诉后访匹配对（全量 + 高置信）
"""

import pandas as pd
import numpy as np
import os, sys, pickle, json, time, re

DATA_DIR = r"E:\mysql\专项数据分析\投诉转信访0620"
OUTPUT_DIR = os.path.join(DATA_DIR, "data")
MODEL_DIR = os.path.join(DATA_DIR, "models")
FEATURE_COLS = ['entity_similarity', 'demand_similarity', 'event_similarity']
sys.stdout.reconfigure(encoding='utf-8')

t0 = time.time()
print("=" * 60)
print("Step 10: 全量推理 v2（改进提取 + 扩时间窗 + BERT）")
print("=" * 60)

# ===== 1. 加载候选对和旧特征 =====
print("\n[1/6] 加载数据...")
new_candidates = pd.read_csv(os.path.join(OUTPUT_DIR, '03_candidate_pairs.csv'))
old_features = pd.read_csv(os.path.join(OUTPUT_DIR, '05_feature_matrix.csv'))
print(f"  新候选对: {len(new_candidates):,}")
print(f"  旧特征矩阵: {len(old_features):,} (含 {old_features['label'].notna().sum()} 条标注)")

# ===== 2. 合并键 =====
print("\n[2/6] 匹配已有特征...")
new_candidates['merge_key'] = new_candidates['complaint_id'].astype(str) + '_' + new_candidates['petition_id'].astype(str)
old_features['merge_key'] = old_features['complaint_id'].astype(str) + '_' + old_features['petition_id'].astype(str)

# 分离有/无旧特征的对
old_keys = set(old_features['merge_key'])
has_old_feat = new_candidates['merge_key'].isin(old_keys)
new_only = new_candidates[~has_old_feat].copy()
existing = new_candidates[has_old_feat].copy()

print(f"  已有特征: {len(existing):,} 对")
print(f"  需新特征: {len(new_only):,} 对")

# ===== 3. 为新增对算 BERT 特征 =====
print("\n[3/6] 为新增对计算 BERT 特征...")

def extract_demand_text(text):
    if pd.isna(text) or not isinstance(text, str):
        return ''
    m = re.search(r'【投诉诉求】\s*(.+?)(?:【|$)', text)
    if m: return m.group(1).strip()
    for kw in ['诉求', '要求', '请求']:
        m = re.search(rf'(?:{kw})[：:]\s*(.+?)(?:\r|\n|$)', text)
        if m: return m.group(1).strip()
    text_len = len(text)
    if text_len > 100: return text[text_len * 2 // 3:]
    return text

# 收集需编码的唯一文本
comp_texts = new_only['complaint_text'].dropna().unique().tolist()
pet_demand_texts = []
pet_full_texts = []
for _, r in new_only.iterrows():
    pet_full = (str(r.get('petition_title', '')) + ' ' +
                str(r.get('petition_summary', '')) + ' ' +
                str(r.get('petition_content', '')))
    pet_demand_texts.append(extract_demand_text(pet_full))
    pet_full_texts.append(pet_full)

# 投诉诉求文本
comp_demand_texts = [extract_demand_text(t) for t in comp_texts]

# 信访唯一文本
pet_full_unique = list(set(pet_full_texts))

print(f"  唯一投诉文本: {len(comp_texts):,}")
print(f"  唯一信访全文: {len(pet_full_unique):,}")
print(f"  ({len(comp_texts) + len(pet_full_unique):,} 个唯一文本需编码)")

# BERT 编码（自动检测 GPU/CPU）
import torch
from sentence_transformers import SentenceTransformer
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"  设备: {device}")
model = SentenceTransformer('BAAI/bge-small-zh-v1.5', device=device)
dim = model.get_sentence_embedding_dimension()
print(f"  模型: BAAI/bge-small-zh-v1.5, 维度: {dim}")

# 编码投诉诉求
emb_comp_demand = model.encode(comp_demand_texts, show_progress_bar=True, batch_size=256)
# 编码投诉全文
emb_comp_full = model.encode(comp_texts, show_progress_bar=True, batch_size=256)
# 编码信访全文
emb_pet_full = model.encode(pet_full_unique, show_progress_bar=True, batch_size=256)

# 构建查找表
comp_demand_map = dict(zip(comp_texts, emb_comp_demand))
comp_full_map = dict(zip(comp_texts, emb_comp_full))
pet_full_map = dict(zip(pet_full_unique, emb_pet_full))

def cos_sim(a, b):
    a_norm = a / np.linalg.norm(a)
    b_norm = b / np.linalg.norm(b)
    return float(np.clip(np.dot(a_norm, b_norm), 0.0, 1.0))

# 为每个新对计算特征
entity_sims, demand_sims, event_sims = [], [], []
for _, r in new_only.iterrows():
    comp_text = str(r.get('complaint_text', ''))
    pet_text = (str(r.get('petition_title', '')) + ' ' +
                str(r.get('petition_summary', '')) + ' ' +
                str(r.get('petition_content', '')))

    # entity: 直接拿召回层的 score
    entity_sims.append(r.get('entity_score', 0.5))

    # demand: 投诉诉求 vs 信访诉求
    if comp_text in comp_demand_map and pet_text in pet_full_map:
        d_sim = cos_sim(comp_demand_map[comp_text], pet_full_map[pet_text])
    else:
        d_sim = 0.5
    demand_sims.append(d_sim)

    # event: 投诉全文 vs 信访全文
    if comp_text in comp_full_map and pet_text in pet_full_map:
        e_sim = cos_sim(comp_full_map[comp_text], pet_full_map[pet_text])
    else:
        e_sim = 0.5
    event_sims.append(e_sim)

print(f"  新增对特征计算完成")
print(f"    新entity: mean={np.mean(entity_sims):.4f}")
print(f"    新demand: mean={np.mean(demand_sims):.4f}")
print(f"    新event:  mean={np.mean(event_sims):.4f}")

# ===== 4. 合并特征矩阵 =====
print("\n[4/6] 合并特征矩阵...")

# 构建新特征 DataFrame
new_feat_df = pd.DataFrame({
    'merge_key': new_only['merge_key'].values,
    'complaint_id': new_only['complaint_id'].values,
    'petition_id': new_only['petition_id'].values,
    'entity_similarity': entity_sims,
    'demand_similarity': demand_sims,
    'event_similarity': event_sims,
    'label': np.nan,
})
# 从旧特征合并标注
for _, row in old_features[old_features['label'].notna()].iterrows():
    mask = new_feat_df['merge_key'] == row['merge_key']
    if mask.any():
        new_feat_df.loc[mask, 'label'] = row['label']

# 构建旧特征 DataFrame（已有标注）
old_feat_df = old_features[['merge_key', 'complaint_id', 'petition_id',
                             'entity_similarity', 'demand_similarity', 'event_similarity', 'label']].copy()

# 合并
full_feat = pd.concat([old_feat_df, new_feat_df], ignore_index=True)
full_feat = full_feat.drop_duplicates(subset=['merge_key'], keep='first')

print(f"  合并后特征矩阵: {len(full_feat):,} 行")
print(f"  有标注: {full_feat['label'].notna().sum()} 条")
if full_feat['label'].notna().any():
    labeled = full_feat[full_feat['label'].notna()]
    print(f"    正样本(匹配): {(labeled['label']==1).sum()}")
    print(f"    负样本(不匹配): {(labeled['label']==0).sum()}")

# ===== 5. 加载模型并推理 =====
print("\n[5/6] 全量推理...")
model_path = os.path.join(MODEL_DIR, 'xgboost_matcher.pkl')
with open(model_path, 'rb') as f:
    xgb_model = pickle.load(f)

config_path = os.path.join(MODEL_DIR, 'feature_config.json')
with open(config_path, 'r', encoding='utf-8') as f:
    config = json.load(f)

threshold = config.get('threshold', 0.5)
print(f"  模型阈值: {threshold:.4f}")
print(f"  特征重要性: {xgb_model.feature_importances_}")

X_all = full_feat[FEATURE_COLS].values.astype(np.float64)
proba_all = xgb_model.predict_proba(X_all)[:, 1]

full_feat['match_probability'] = proba_all
full_feat['predicted_match'] = (proba_all >= threshold).astype(int)
full_feat['risk_level'] = pd.cut(proba_all, bins=[-0.01, 0.3, 0.7, 1.01],
                                  labels=['低风险', '中风险', '高风险'])

n_matched = full_feat['predicted_match'].sum()
print(f"  全量: {len(full_feat):,} → 预测匹配: {n_matched:,} ({n_matched/len(full_feat)*100:.1f}%)")

# ===== 6. 合并详情并输出 =====
print("\n[6/6] 合并详情并输出匹配对...")

# 合并详情字段
merge_cols = ['complaint_text', 'complaint_satisfaction_attitude', 'complaint_satisfaction_result',
              'complaint_dept', 'complaint_time', 'petition_title', 'petition_summary',
              'petition_content', 'petition_category', 'petition_system', 'petition_purpose',
              'petition_name', 'petition_time', 'match_type', 'company_match', 'address_match',
              'days_diff', 'merge_key']
detail_df = new_candidates[merge_cols].copy()
detail_df['merge_key'] = detail_df['merge_key'].astype(str)

full_feat['merge_key'] = full_feat['merge_key'].astype(str)
merged = full_feat.merge(detail_df, on='merge_key', how='left', suffixes=('', '_dup'))

# 只保留 先诉后访（投诉在前，信访在后）
merged['days_diff'] = pd.to_numeric(merged['days_diff'], errors='coerce')
after_complaint = merged[(merged['days_diff'].notna()) & (merged['days_diff'] > 0)].copy()
print(f"  先诉后访（投诉在前）: {len(after_complaint):,} 对")

# 保存全量结果
result_path = os.path.join(OUTPUT_DIR, '07_full_matching_results_v2.csv')
merged.to_csv(result_path, index=False, encoding='utf-8-sig')
print(f"  全量结果: {result_path}")

# 保存先诉后访全量
after_comp_path = os.path.join(OUTPUT_DIR, '07_full_before_petition.csv')
after_complaint.to_csv(after_comp_path, index=False, encoding='utf-8-sig')
print(f"  先诉后访全量: {after_comp_path} ({len(after_complaint):,} 对)")

# 先诉后访匹配对（predicted_match=1）
matched = after_complaint[after_complaint['predicted_match'] == 1].sort_values(
    'match_probability', ascending=False)
matched_path = os.path.join(OUTPUT_DIR, '07_matched_pairs_v2.csv')
matched.to_csv(matched_path, index=False, encoding='utf-8-sig')
print(f"  先诉后访匹配对: {matched_path} ({len(matched):,} 对)")

# 先诉后访高置信度（≥0.9）
high_conf = matched[matched['match_probability'] >= 0.9]
high_path = os.path.join(OUTPUT_DIR, '07_high_confidence_matches_v2.csv')
high_conf.to_csv(high_path, index=False, encoding='utf-8-sig')

# 按 先诉后访/先访后诉/既诉又访 拆分高置信
after_pet = merged[(merged['days_diff'] < 0) & (merged['match_probability'] >= 0.9)]
same_time = merged[(merged['days_diff'] == 0) & (merged['match_probability'] >= 0.9)]

print(f"  先诉后访匹配对: {len(matched):,}")
print(f"    高置信(≥0.9): {len(high_conf):,}")
print(f"    中置信(0.7-0.9): {(matched['match_probability'].between(0.7, 0.9)).sum():,}")
print(f"    低置信(0.5-0.7): {(matched['match_probability'].between(0.5, 0.7)).sum():,}")

# ===== 统计摘要 =====
print(f"\n=== 结果对比（改进前 vs 改进后）===")
print(f"  指标                改进前         改进后")
print(f"  candidate对         67,971        {len(merged):,}")
print(f"  匹配对              23,343        {len(matched):,}")
print(f"  高置信(≥0.9)       1,923         {len(high_conf):,}")
print(f"  唯一信访匹配        5,058/22,979  {merged[merged['predicted_match']==1]['petition_id'].nunique():,}/{22_979}")
print(f"  唯一投诉匹配        8,066/861,899  {merged[merged['predicted_match']==1]['complaint_id'].nunique():,}/861,899")

elapsed = time.time() - t0
print(f"\n总耗时: {elapsed:.0f}秒")
