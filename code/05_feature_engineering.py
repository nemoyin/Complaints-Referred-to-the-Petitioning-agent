"""
Step 5: 三维特征工程
- feature_1: 被投诉主体相似度 (0-1)
- feature_2: 诉求相似度 (0-1)
- feature_3: 事件事实相似度 (0-1)

方法：
  - 实体相似度：基于Step 2提取结果，精确匹配=1.0，模糊匹配=编辑距离分/100
  - 诉求相似度：提取诉求段落后用Sentence-BERT向量化，计算余弦相似度
  - 事件相似度：全文本Sentence-BERT向量化，计算余弦相似度

输入: data/03_candidate_pairs.csv (召回层输出)
输出: data/05_feature_matrix.csv (含3维特征 + label)
"""

import pandas as pd
import numpy as np
from dotenv import load_dotenv
import os
import json
import re
import time
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# 配置
# ============================================================
DATA_DIR = r"E:\mysql\专项数据分析\投诉转信访0620"
OUTPUT_DIR = os.path.join(DATA_DIR, "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 尝试导入sentence-transformers
try:
    from sentence_transformers import SentenceTransformer
    HAS_SBERT = True
except ImportError:
    HAS_SBERT = False
    print("WARNING: sentence-transformers not installed. Will install or use fallback.")


def load_candidate_pairs():
    """加载召回层输出的候选对"""
    csv_path = os.path.join(OUTPUT_DIR, '03_candidate_pairs.csv')
    df = pd.read_csv(csv_path)
    print(f"加载候选对: {len(df):,} 条")
    return df


def extract_demand_text(text):
    """
    从投诉/信访文本中提取诉求段落
    投诉文本可能有标签，信访文本需要从全文提取诉求部分
    """
    if pd.isna(text) or not isinstance(text, str):
        return ''

    # 尝试标签提取
    demand_match = re.search(r'【投诉诉求】\s*(.+?)(?:【|$)', text)
    if demand_match:
        return demand_match.group(1).strip()

    # 尝试关键词定位
    for keyword in ['诉求', '要求', '请求']:
        match = re.search(rf'(?:{keyword})[：:]\s*(.+?)(?:\r|\n|$)', text)
        if match:
            return match.group(1).strip()

    # 回退：返回文本后1/3（诉求通常在末尾）
    text_len = len(text)
    if text_len > 100:
        return text[text_len * 2 // 3:]

    return text


def compute_entity_similarity(df):
    """
    feature_1: 实体相似度
    - 基于召回层的 entity_score 作为基础
    - 精确匹配=1.0, 模糊匹配按rapidfuzz分归一化
    """
    print("\n[Feature 1/3] 计算实体相似度...")

    # 直接使用召回层的entity_score作为实体维度
    entity_scores = df['entity_score'].fillna(0).values

    print(f"  范围: [{entity_scores.min():.4f}, {entity_scores.max():.4f}]")
    print(f"  均值: {entity_scores.mean():.4f}")
    print(f"  中位数: {np.median(entity_scores):.4f}")

    return entity_scores


def load_sbert_model():
    """加载中文Sentence-BERT模型（GPU加速）"""
    import os
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "YOUR_HF_TOKEN")
    from sentence_transformers import SentenceTransformer
    print("加载中文Sentence-BERT模型 (BAAI/bge-small-zh-v1.5, GPU)...")
    model = SentenceTransformer('BAAI/bge-small-zh-v1.5', device='cuda')
    print(f"  模型维度: {model.get_sentence_embedding_dimension()}")
    print(f"  设备: {model.device}")
    return model


def compute_demand_similarity_bert(df, model):
    """
    feature_2: 诉求相似度 (Sentence-BERT版本)
    """
    print("\n[Feature 2/3] 计算诉求相似度 (BGE)...")

    complaint_demands = []
    petition_demands = []
    for _, row in df.iterrows():
        comp_text = str(row.get('complaint_text', ''))
        pet_text = str(row.get('petition_content', '')) + ' ' + str(row.get('petition_summary', ''))
        comp_demand = extract_demand_text(comp_text)
        if not comp_demand:
            comp_demand = comp_text[-500:]
        complaint_demands.append(comp_demand)
        pet_demand = extract_demand_text(pet_text)
        if not pet_demand:
            pet_demand = pet_text[:1000]
        petition_demands.append(pet_demand)

    print(f"  Encoding {len(complaint_demands):,} demand texts...")
    t0 = time.time()
    emb_c = model.encode(complaint_demands, show_progress_bar=False, batch_size=256)
    emb_p = model.encode(petition_demands, show_progress_bar=False, batch_size=256)

    similarities = []
    for i in range(len(emb_c)):
        sim = cosine_similarity(emb_c[i].reshape(1, -1), emb_p[i].reshape(1, -1))[0][0]
        similarities.append(max(0.0, min(1.0, sim)))
    similarities = np.array(similarities)

    print(f"  完成 ({time.time()-t0:.0f}s)")
    print(f"  范围: [{similarities.min():.4f}, {similarities.max():.4f}]")
    print(f"  均值: {similarities.mean():.4f}")
    return similarities


def compute_event_similarity_bert(df, model):
    """
    feature_3: 事件事实相似度 (Sentence-BERT版本)
    """
    print("\n[Feature 3/3] 计算事件相似度 (BGE)...")

    complaint_texts = []
    petition_texts = []
    for _, row in df.iterrows():
        comp = str(row.get('complaint_text', ''))
        pet = (str(row.get('petition_title', '')) + ' ' +
               str(row.get('petition_summary', '')) + ' ' +
               str(row.get('petition_content', '')))
        complaint_texts.append(comp)
        petition_texts.append(pet)

    print(f"  Encoding {len(complaint_texts):,} full texts...")
    t0 = time.time()
    emb_c = model.encode(complaint_texts, show_progress_bar=False, batch_size=64)
    emb_p = model.encode(petition_texts, show_progress_bar=False, batch_size=64)

    similarities = []
    for i in range(len(emb_c)):
        sim = cosine_similarity(emb_c[i].reshape(1, -1), emb_p[i].reshape(1, -1))[0][0]
        similarities.append(max(0.0, min(1.0, sim)))
    similarities = np.array(similarities)

    print(f"  完成 ({time.time()-t0:.0f}s)")
    print(f"  范围: [{similarities.min():.4f}, {similarities.max():.4f}]")
    print(f"  均值: {similarities.mean():.4f}")
    return similarities


def compute_demand_similarity(df, model=None):
    """feature_2 fallback: jieba+TF-IDF"""
    import jieba
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim

    print("\n[Feature 2/3] 计算诉求相似度 (jieba + TF-IDF fallback)...")
    complaint_demands = []
    petition_demands = []
    for _, row in df.iterrows():
        comp_text = str(row.get('complaint_text', ''))
        pet_text = str(row.get('petition_content', '')) + ' ' + str(row.get('petition_summary', ''))
        comp_demand = extract_demand_text(comp_text)
        if not comp_demand: comp_demand = comp_text[-500:]
        complaint_demands.append(comp_demand)
        pet_demand = extract_demand_text(pet_text)
        if not pet_demand: pet_demand = pet_text[:1000]
        petition_demands.append(pet_demand)

    comp_cut = [' '.join(jieba.cut(t)) for t in complaint_demands]
    pet_cut = [' '.join(jieba.cut(t)) for t in petition_demands]
    vectorizer = TfidfVectorizer(max_features=5000, sublinear_tf=True)
    all_vecs = vectorizer.fit_transform(comp_cut + pet_cut)
    similarities = np.array([cos_sim(all_vecs[i], all_vecs[i+len(comp_cut)])[0][0]
                             for i in range(len(comp_cut))])
    print(f"  范围: [{similarities.min():.4f}, {similarities.max():.4f}]")
    print(f"  均值: {similarities.mean():.4f}")
    return similarities


def compute_event_similarity(df, model=None):
    """feature_3 fallback: jieba+TF-IDF"""
    import jieba
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim

    print("\n[Feature 3/3] 计算事件相似度 (jieba + TF-IDF fallback)...")
    complaint_texts = []
    petition_texts = []
    for _, row in df.iterrows():
        comp = str(row.get('complaint_text', ''))
        pet = (str(row.get('petition_title', '')) + ' ' +
               str(row.get('petition_summary', '')) + ' ' +
               str(row.get('petition_content', '')))
        complaint_texts.append(comp)
        petition_texts.append(pet)

    comp_cut = [' '.join(jieba.cut(t)) for t in complaint_texts]
    pet_cut = [' '.join(jieba.cut(t)) for t in petition_texts]
    vectorizer = TfidfVectorizer(max_features=8000, sublinear_tf=True)
    all_vecs = vectorizer.fit_transform(comp_cut + pet_cut)
    similarities = np.array([cos_sim(all_vecs[i], all_vecs[i+len(comp_cut)])[0][0]
                             for i in range(len(comp_cut))])
    print(f"  范围: [{similarities.min():.4f}, {similarities.max():.4f}]")
    print(f"  均值: {similarities.mean():.4f}")
    return similarities


def compute_event_similarity(df, model=None):
    """
    feature_3: 事件事实相似度
    - 对投诉全文和信访全文做jieba + TF-IDF向量化
    - 计算余弦相似度
    """
    import jieba
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim

    print("\n[Feature 3/3] 计算事件相似度 (jieba + TF-IDF)...")

    complaint_texts = []
    petition_texts = []

    for _, row in df.iterrows():
        comp = str(row.get('complaint_text', ''))
        pet = (str(row.get('petition_title', '')) + ' ' +
               str(row.get('petition_summary', '')) + ' ' +
               str(row.get('petition_content', '')))
        complaint_texts.append(comp)
        petition_texts.append(pet)

    # jieba分词
    print(f"  分词处理 {len(complaint_texts):,} 对全文...")
    comp_cut = [' '.join(jieba.cut(t)) for t in complaint_texts]
    pet_cut = [' '.join(jieba.cut(t)) for t in petition_texts]

    # TF-IDF向量化
    all_texts = comp_cut + pet_cut
    vectorizer = TfidfVectorizer(max_features=8000, sublinear_tf=True)
    t0 = time.time()
    all_vecs = vectorizer.fit_transform(all_texts)
    comp_vecs = all_vecs[:len(comp_cut)]
    pet_vecs = all_vecs[len(comp_cut):]

    # 逐对余弦相似度
    similarities = []
    for i in range(len(comp_cut)):
        sim = cos_sim(comp_vecs[i], pet_vecs[i])[0][0]
        similarities.append(max(0.0, min(1.0, sim)))
    similarities = np.array(similarities)

    elapsed = time.time() - t0
    print(f"  完成 ({elapsed:.0f}s)")
    print(f"  范围: [{similarities.min():.4f}, {similarities.max():.4f}]")
    print(f"  均值: {similarities.mean():.4f}")

    return similarities


def main():
    t0 = time.time()
    print("=" * 60)
    print("投诉转信访分析 - Step 5: 三维特征工程")
    print("=" * 60)

    df = load_candidate_pairs()
    if len(df) == 0:
        print("ERROR: 无候选对数据，请先运行 Step 3")
        return

    # 尝试加载Sentence-BERT，失败则用jieba+TF-IDF
    model = None
    use_bert = False
    try:
        model = load_sbert_model()
        use_bert = True
        print("  使用 BGE Sentence-BERT 方案")
    except Exception as e:
        print(f"  BGE 加载失败: {e}")
        print("  回退到 jieba + TF-IDF 方案")

    f1 = compute_entity_similarity(df)
    if use_bert:
        f2 = compute_demand_similarity_bert(df, model)
        f3 = compute_event_similarity_bert(df, model)
    else:
        f2 = compute_demand_similarity(df, None)
        f3 = compute_event_similarity(df, None)

    # 构建特征矩阵
    feature_df = pd.DataFrame({
        'pair_id': df['pair_id'] if 'pair_id' in df.columns else range(len(df)),
        'complaint_id': df['complaint_id'],
        'petition_id': df['petition_id'],
        'entity_similarity': f1,
        'demand_similarity': f2,
        'event_similarity': f3,
        'label': df['label'].fillna('') if 'label' in df.columns else '',
    })

    # 保存
    feature_path = os.path.join(OUTPUT_DIR, '05_feature_matrix.csv')
    feature_df.to_csv(feature_path, index=False, encoding='utf-8-sig')
    print(f"\n特征矩阵已保存: {feature_path}")
    print(f"  {len(feature_df)} 行, {len(feature_df.columns)} 列")

    # 统计
    print(f"\n特征相关性矩阵:")
    corr = feature_df[['entity_similarity', 'demand_similarity', 'event_similarity']].corr()
    print(corr.to_string())

    elapsed = time.time() - t0
    print(f"\nStep 5 完成！耗时: {elapsed:.0f}秒")


if __name__ == "__main__":
    main()
