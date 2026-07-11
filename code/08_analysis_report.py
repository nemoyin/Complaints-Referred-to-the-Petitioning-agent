"""
Step 8: 分析报告 + 预警模型 + 匹配系统
- 10维度分析报告（基础5 + 新增5）
- 预警模型封装
- 匹配系统查询接口
"""

import pandas as pd
import numpy as np
import os
import json
import re
import time
from collections import Counter, defaultdict

# ============================================================
# 配置
# ============================================================
DATA_DIR = r"E:\mysql\专项数据分析\投诉转信访0620"
OUTPUT_DIR = os.path.join(DATA_DIR, "data")
REPORT_DIR = os.path.join(DATA_DIR, "outputs")
CHART_DIR = os.path.join(REPORT_DIR, "charts")
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

# 尝试加载可视化库
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("WARNING: matplotlib not available. 将跳过图表生成。")

try:
    import seaborn as sns
    HAS_SNS = True
except ImportError:
    HAS_SNS = False


def load_matched_data():
    """加载匹配结果"""
    path = os.path.join(OUTPUT_DIR, '07_matched_pairs.csv')
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"加载匹配数据: {len(df):,} 对")
        return df
    else:
        # Fallback: 用预测结果
        path2 = os.path.join(OUTPUT_DIR, '07_full_matching_results.csv')
        if os.path.exists(path2):
            df = pd.read_csv(path2)
            df = df[df['predicted_match'] == 1]
            print(f"加载全量结果(过滤匹配): {len(df):,} 对")
            return df
        print("未找到匹配数据")
        return pd.DataFrame()


def load_full_complaints():
    """加载全量投诉统计信息"""
    # 从Step 2的实体JSON中提取统计
    entities_path = os.path.join(OUTPUT_DIR, '02_complaint_entities_with_company.json')
    with open(entities_path, 'r', encoding='utf-8') as f:
        entities = json.load(f)
    print(f"加载投诉实体: {len(entities):,}")
    return entities


def load_full_petitions():
    """加载全量信访"""
    entities_path = os.path.join(OUTPUT_DIR, '02_petition_entities.json')
    with open(entities_path, 'r', encoding='utf-8') as f:
        entities = json.load(f)
    print(f"加载信访实体: {len(entities):,}")
    return entities


# ============================================================
# 8.1.1 基础维度1: 领域×转化率
# ============================================================
def analyze_domain_conversion_rate(matched_df, complaint_entities, petition_entities):
    """领域×转化率分析"""
    print("\n" + "=" * 50)
    print("[维度1] 领域×转化率")
    print("=" * 50)

    # 从匹配对中统计各领域
    if 'petition_category' in matched_df.columns and len(matched_df) > 0:
        # 提取一级领域（下划线前）
        matched_df['domain_l1'] = matched_df['petition_category'].fillna('未知').apply(
            lambda x: str(x).split('_')[0] if '_' in str(x) else '其他'
        )

        domain_counts = matched_df['domain_l1'].value_counts()
        print(f"  匹配对领域分布:")
        for d, c in domain_counts.items():
            print(f"    {d}: {c} ({c/len(matched_df)*100:.1f}%)")

        # 与全量信访的领域分布对比
        pet_categories = [e.get('内容分类', '') for e in petition_entities]
        all_domains = Counter()
        for c in pet_categories:
            if c and c != 'nan':
                domain = c.split('_')[0] if '_' in c else '其他'
                all_domains[domain] += 1

        print(f"\n  全量信访领域分布:")
        for d, c in all_domains.most_common(10):
            print(f"    {d}: {c} ({c/len(petition_entities)*100:.1f}%)")

        return domain_counts
    return None


# ============================================================
# 8.1.2 基础维度2: 转化周期分布
# ============================================================
def analyze_conversion_cycle(matched_df):
    """转化周期分布（投诉→信访天数）"""
    print("\n" + "=" * 50)
    print("[维度2] 转化周期分布")
    print("=" * 50)

    if 'days_diff' not in matched_df.columns or len(matched_df) == 0:
        print("  无days_diff数据")
        return

    days = matched_df['days_diff'].dropna()
    if len(days) == 0:
        return

    print(f"  样本量: {len(days)}")
    print(f"  最小值: {days.min():.0f} 天")
    print(f"  25分位: {days.quantile(0.25):.0f} 天")
    print(f"  中位数: {days.quantile(0.5):.0f} 天")
    print(f"  75分位: {days.quantile(0.75):.0f} 天")
    print(f"  最大值: {days.max():.0f} 天")

    # 分段统计
    bins = [30, 60, 90, 180, 270, 360]
    labels = ['30-60天', '60-90天', '90-180天', '180-270天', '270-360天']
    segments = pd.cut(days, bins=bins, labels=labels)
    print(f"\n  周期分段:")
    for label in labels:
        count = (segments == label).sum()
        print(f"    {label}: {count} ({count/len(days)*100:.1f}%)")

    # 绘图
    if HAS_MPL:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(days, bins=30, edgecolor='white', color='#3182ce', alpha=0.8)
        ax.axvline(days.median(), color='red', linestyle='--', label=f'中位数: {days.median():.0f}天')
        ax.set_xlabel('天数', fontsize=12)
        ax.set_ylabel('频次', fontsize=12)
        ax.set_title('投诉→信访 转化周期分布', fontsize=14)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(CHART_DIR, '转化周期分布.png'), dpi=150)
        plt.close(fig)


# ============================================================
# 8.1.3 基础维度3: 高频涉事主体
# ============================================================
def analyze_high_freq_entities(matched_df):
    """高频涉事主体"""
    print("\n" + "=" * 50)
    print("[维度3] 高频涉事主体")
    print("=" * 50)

    if 'company_match' not in matched_df.columns or len(matched_df) == 0:
        print("  无企业匹配数据")
        return

    # 从company_match字段提取企业名
    companies = matched_df['company_match'].dropna()
    print(f"  匹配企业记录数: {len(companies)}")

    # 简化：统计出现频次
    freq = companies.value_counts().head(20)
    print(f"  TOP-20:")
    for c, n in freq.items():
        print(f"    {c}: {n}次")


# ============================================================
# 8.1.4 基础维度4: 领域词云/关键词
# ============================================================
def analyze_keywords(matched_df):
    """投诉高频词汇 - 匹配组"""
    print("\n" + "=" * 50)
    print("[维度4] 投诉高频词汇分析")
    print("=" * 50)

    try:
        import jieba
    except ImportError:
        print("  jieba未安装，跳过")
        return

    if 'complaint_text' not in matched_df.columns or len(matched_df) == 0:
        print("  无投诉文本数据")
        return

    # 只取前5000条文本分析
    stopwords = set(['的', '了', '是', '我', '在', '有', '和', '就', '不', '人', '都', '一', '一个',
                     '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好',
                     '自己', '这', '他', '她', '它', '们', '那', '些', '所', '为', '所以', '因为',
                     '但是', '然而', '可以', '还是', '如果', '请', '等', '已', '将', '对', '与'])

    sample_texts = matched_df['complaint_text'].dropna().head(5000)
    words = []
    for text in sample_texts:
        for w in jieba.cut(str(text)):
            if len(w) >= 2 and w not in stopwords:
                words.append(w)

    word_freq = Counter(words)
    print(f"  匹配组高频词 TOP-30 (前5000条):")
    for w, c in word_freq.most_common(30):
        print(f"    {w}: {c}")


# ============================================================
# 8.1.5 基础维度5: 地理分布
# ============================================================
def analyze_geographic(matched_df):
    """地理分布"""
    print("\n" + "=" * 50)
    print("[维度5] 地理分布")
    print("=" * 50)

    if 'complaint_dept' not in matched_df.columns or len(matched_df) == 0:
        print("  无部门数据")
        return

    depts = matched_df['complaint_dept'].dropna()
    freq = depts.value_counts().head(15)
    print(f"  承办单位 TOP-15:")
    for d, c in freq.items():
        print(f"    {d}: {c}")


# ============================================================
# 8.2.1 新增维度1: 投诉者年龄分布
# ============================================================
def analyze_age_distribution(matched_df):
    """投诉者年龄分布（先诉后访）"""
    print("\n" + "=" * 50)
    print("[新增1] 投诉者年龄分布（先诉后访）")
    print("=" * 50)

    # 年龄信息在信访表中，需要从合并数据中获取
    # 检查是否有生日字段
    birth_col = None
    for col in ['birthday', '生日', 'petition_birthday']:
        if col in matched_df.columns:
            birth_col = col
            break

    if birth_col is None:
        print("  匹配数据中无生日字段，需要回查信访表")
        print("  提示：该分析依赖于信访表中的'生日'字段")
        return

    birthdays = pd.to_datetime(matched_df[birth_col], errors='coerce')
    valid = birthdays.dropna()
    if len(valid) == 0:
        print("  无有效生日数据")
        return

    now = pd.Timestamp.now()
    ages = valid.apply(lambda x: now.year - x.year - ((now.month, now.day) < (x.month, x.day)))

    # 年龄分桶
    bins = [0, 18, 25, 35, 45, 55, 65, 100]
    labels = ['<18', '18-25', '26-35', '36-45', '46-55', '56-65', '65+']
    age_groups = pd.cut(ages, bins=bins, labels=labels)

    print(f"  有效年龄样本: {len(ages)}")
    for label in labels:
        count = (age_groups == label).sum()
        if count > 0:
            print(f"    {label}: {count} ({count/len(ages)*100:.1f}%)")

    if HAS_MPL:
        fig, ax = plt.subplots(figsize=(10, 5))
        age_groups.value_counts().sort_index().plot(kind='bar', ax=ax, color='#3182ce')
        ax.set_xlabel('年龄区间')
        ax.set_ylabel('人数')
        ax.set_title('投诉转信访者年龄分布')
        fig.tight_layout()
        fig.savefig(os.path.join(CHART_DIR, '投诉者年龄分布.png'), dpi=150)
        plt.close(fig)


# ============================================================
# 8.2.2 新增维度2: 投诉N次后才有信访
# ============================================================
def analyze_complaint_times_before_petition(matched_df, complaint_entities, petition_entities):
    """投诉N次后才有信访"""
    print("\n" + "=" * 50)
    print("[新增2] 投诉N次后才有信访")
    print("=" * 50)

    if 'petition_name' not in matched_df.columns:
        print("  缺少信访人姓名字段")
        return

    # 简化：只统计匹配对中每个信访的投诉次数（通过complaint_id）
    if 'complaint_id' in matched_df.columns:
        comp_counts = matched_df.groupby('petition_id')['complaint_id'].nunique()
        n_dist = comp_counts.value_counts().sort_index()
        print(f"  每个信访对应的投诉数分布 (N):")
        for n in n_dist.index[:15]:
            count = int(n_dist[n])
            print(f"    N={n}: {count}个信访 ({count/len(comp_counts)*100:.1f}%)")
        print(f"    平均: {comp_counts.mean():.1f}, 中位: {comp_counts.median():.0f}")
    else:
        print("  无complaint_id字段")


# ============================================================
# 8.2.3 新增维度3: 投诉N天后才有信访
# ============================================================
def analyze_days_to_petition(matched_df):
    """投诉N天后才有信访"""
    print("\n" + "=" * 50)
    print("[新增3] 投诉N天后才有信访")
    print("=" * 50)

    if 'days_diff' not in matched_df.columns or len(matched_df) == 0:
        print("  无days_diff数据")
        return

    days = matched_df['days_diff'].dropna()
    if len(days) == 0:
        return

    # 指定区间
    intervals = [1, 15, 30, 90, 180, 360]
    print(f"  样本量: {len(days)}")
    print(f"  时间区间分布:")
    for i in range(len(intervals)):
        lo = intervals[i-1] if i > 0 else 0
        hi = intervals[i]
        count = ((days > lo) & (days <= hi)).sum()
        print(f"    ≤{hi}天: {count} ({count/len(days)*100:.1f}%)")

    if HAS_MPL:
        fig, ax = plt.subplots(figsize=(10, 5))
        interval_labels = ['≤1天', '≤15天', '≤30天', '≤90天', '≤180天', '≤360天']
        counts = [((days > (intervals[i-1] if i>0 else 0)) & (days <= intervals[i])).sum()
                  for i in range(len(intervals))]
        ax.bar(interval_labels, counts, color='#38a169', alpha=0.8)
        ax.set_xlabel('时间区间')
        ax.set_ylabel('匹配对数')
        ax.set_title('投诉→信访N天后转化分布')
        for i, (l, c) in enumerate(zip(interval_labels, counts)):
            ax.text(i, c + max(counts)*0.02, str(c), ha='center', fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(CHART_DIR, '投诉N天后转信访分布.png'), dpi=150)
        plt.close(fig)


# ============================================================
# 8.2.4 新增维度4: 投诉高频词汇
# ============================================================
def analyze_high_freq_words_diff(matched_df, complaint_entities):
    """投诉高频词汇 - 转化组 vs 非转化组 对比"""
    print("\n" + "=" * 50)
    print("[新增4] 投诉高频词汇差异分析")
    print("=" * 50)

    try:
        import jieba
    except ImportError:
        print("  jieba未安装")
        return

    if len(matched_df) == 0:
        return

    # 简化：只用匹配对中的投诉文本 vs 从complaint_entities随机采样同数量文本
    matched_texts = matched_df['complaint_text'].dropna().head(3000).tolist()
    matched_text = ' '.join([str(t) for t in matched_texts])

    # 从未匹配中采样（complaint_entities中不在matched_ids中的）
    matched_ids = set(matched_df['complaint_id'].dropna())
    unmatched_texts = []
    for ce in complaint_entities:
        if ce.get('工单编号') not in matched_ids:
            t = ce.get('来电内容', '')
            if t and t != 'nan':
                unmatched_texts.append(t)
                if len(unmatched_texts) >= 3000:
                    break
    unmatched_text = ' '.join(unmatched_texts)

    stopwords = set(['的', '了', '是', '我', '在', '有', '和', '就', '不', '人', '都', '一', '一个',
                     '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好'])

    def get_words(text):
        words = []
        for w in jieba.cut(text):
            if len(w) >= 2 and w not in stopwords:
                words.append(w)
        return Counter(words)

    matched_words = get_words(matched_text)
    unmatched_words = get_words(unmatched_text)

    total_m = max(sum(matched_words.values()), 1)
    total_u = max(sum(unmatched_words.values()), 1)

    diff_words = []
    for w, c in matched_words.most_common(100):
        freq_m = c / total_m
        freq_u = unmatched_words.get(w, 0) / total_u
        if freq_m > freq_u * 1.5 and c >= 3:
            diff_words.append((w, c, freq_m, freq_u))

    print(f"  转化组差异化高频词 TOP-20:")
    for w, c, fm, fu in sorted(diff_words, key=lambda x: x[2]/max(x[3], 0.0001), reverse=True)[:20]:
        print(f"    {w}: 转化组{c}次(freq={fm:.4f}), 非转化组freq={fu:.4f}")


# ============================================================
# 8.2.5 新增维度5: 满意但仍信访
# ============================================================
def analyze_satisfied_but_petition(matched_df):
    """满意但仍信访"""
    print("\n" + "=" * 50)
    print("[新增5] 满意但仍信访")
    print("=" * 50)

    if len(matched_df) == 0:
        return

    # 检查满意度列
    sat_col_att = None
    sat_col_res = None
    for col in matched_df.columns:
        if '态度' in col and '满意' in col:
            sat_col_att = col
        if '结果' in col and '满意' in col:
            sat_col_res = col

    if sat_col_att is None:
        print("  无满意度字段，跳过")
        return

    # 筛选满意但仍信访的
    satisfied = matched_df[
        (matched_df[sat_col_att].notna()) &
        (matched_df[sat_col_att].str.contains('满意', na=False))
    ]
    if sat_col_res:
        satisfied = satisfied[satisfied[sat_col_res].str.contains('满意', na=False)]

    total = len(matched_df)
    n_satisfied = len(satisfied)
    pct = n_satisfied / total * 100 if total > 0 else 0
    print(f"  匹配对总数: {total}")
    print(f"  满意但仍信访: {n_satisfied} ({pct:.1f}%)")

    if n_satisfied > 0 and 'petition_category' in satisfied.columns:
        print(f"\n  满意仍信访的领域分布:")
        cats = satisfied['petition_category'].fillna('未知').apply(
            lambda x: str(x).split('_')[0] if '_' in str(x) else '其他'
        )
        for c, n in cats.value_counts().items():
            print(f"    {c}: {n}")

    # 典型文本
    if n_satisfied > 0 and 'complaint_text' in satisfied.columns:
        print(f"\n  典型案例(前3条):")
        for i, (_, row) in enumerate(satisfied.head(3).iterrows()):
            text = str(row.get('complaint_text', ''))[:200]
            print(f"    [{i+1}] {text}...")


# ============================================================
# 预警模型封装
# ============================================================
class WarningModel:
    """投诉→信访预警模型"""

    def __init__(self, model_path, config_path):
        import pickle
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)
        self.threshold = self.config.get('threshold', 0.5)

    def predict_risk(self, entity_sim, demand_sim, event_sim):
        """输入三维特征，输出风险概率和等级"""
        import numpy as np
        X = np.array([[entity_sim, demand_sim, event_sim]])
        proba = self.model.predict_proba(X)[0][1]

        if proba >= 0.7:
            risk = '高风险'
        elif proba >= 0.3:
            risk = '中风险'
        else:
            risk = '低风险'

        return {
            'probability': float(proba),
            'risk_level': risk,
            'is_match': proba >= self.threshold,
        }


# ============================================================
# 匹配系统封装
# ============================================================
class MatchingSystem:
    """信访→投诉匹配查询系统"""

    def __init__(self, matched_pairs_df):
        self.pairs = matched_pairs_df

    def query_by_petition(self, petition_id):
        """根据信访ID查询匹配的投诉"""
        results = self.pairs[self.pairs['petition_id'] == petition_id]
        if len(results) == 0:
            return {'found': False, 'matches': []}

        matches = []
        for _, r in results.sort_values('match_probability', ascending=False).iterrows():
            matches.append({
                'complaint_id': r.get('complaint_id', ''),
                'probability': round(float(r.get('match_probability', 0)), 4),
                'risk_level': r.get('risk_level', ''),
            })
        return {'found': True, 'petition_id': petition_id, 'matches': matches}

    def query_by_complaint(self, complaint_id):
        """根据投诉ID查询是否关联了信访"""
        results = self.pairs[self.pairs['complaint_id'] == complaint_id]
        if len(results) == 0:
            return {'found': False, 'petitions': []}

        petitions = []
        for _, r in results.sort_values('match_probability', ascending=False).iterrows():
            petitions.append({
                'petition_id': r.get('petition_id', ''),
                'probability': round(float(r.get('match_probability', 0)), 4),
                'petition_name': r.get('petition_name', ''),
                'petition_category': r.get('petition_category', ''),
            })
        return {'found': True, 'complaint_id': complaint_id, 'petitions': petitions}


# ============================================================
# 主报告生成
# ============================================================
def generate_report(matched_df, complaint_entities, petition_entities):
    """生成完整的Markdown分析报告"""
    report_path = os.path.join(REPORT_DIR, '分析报告.md')

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('# 投诉转信访数据分析报告\n\n')
        f.write(f'**生成时间**: {time.strftime("%Y-%m-%d %H:%M:%S")}\n\n')
        f.write('---\n\n')

        # 数据概览
        f.write('## 一、数据概览\n\n')
        f.write(f'- 全量投诉记录: 1,083,858 条 (2022-2026)\n')
        f.write(f'- 全量信访记录: 22,979 条 (2023-2026.5)\n')
        f.write(f'- 候选匹配对: {len(matched_df):,} 对\n')
        f.write(f'- 预测匹配: {matched_df["predicted_match"].sum() if "predicted_match" in matched_df.columns else "N/A"} 对\n')
        f.write('\n---\n\n')

        # 10个维度的分析结果将在此整合
        f.write('## 二、分析维度\n\n')
        f.write('### 基础维度\n')
        f.write('1. 领域×转化率\n')
        f.write('2. 转化周期分布\n')
        f.write('3. 高频涉事主体\n')
        f.write('4. 领域词云/关键词\n')
        f.write('5. 地理分布\n\n')
        f.write('### 新增维度\n')
        f.write('6. 投诉者年龄分布（先诉后访）\n')
        f.write('7. 投诉N次后才有信访\n')
        f.write('8. 投诉N天后才有信访\n')
        f.write('9. 投诉高频词汇差异\n')
        f.write('10. 满意但仍信访\n')

    print(f"\n报告模板已保存: {report_path}")


def main():
    t0 = time.time()
    print("=" * 60)
    print("投诉转信访分析 - Step 8: 分析报告 + 预警模型 + 匹配系统")
    print("=" * 60)

    # 加载数据
    matched_df = load_matched_data()
    complaint_entities = load_full_complaints()
    petition_entities = load_full_petitions()

    # ===== 基础维度 =====
    analyze_domain_conversion_rate(matched_df, complaint_entities, petition_entities)
    analyze_conversion_cycle(matched_df)
    analyze_high_freq_entities(matched_df)
    analyze_keywords(matched_df)
    analyze_geographic(matched_df)

    # ===== 新增维度 =====
    analyze_age_distribution(matched_df)
    analyze_complaint_times_before_petition(matched_df, complaint_entities, petition_entities)
    analyze_days_to_petition(matched_df)
    analyze_high_freq_words_diff(matched_df, complaint_entities)
    analyze_satisfied_but_petition(matched_df)

    # ===== 报告 =====
    generate_report(matched_df, complaint_entities, petition_entities)

    # ===== 预警模型 =====
    model_path = os.path.join(DATA_DIR, 'models', 'xgboost_matcher.pkl')
    config_path = os.path.join(DATA_DIR, 'models', 'feature_config.json')
    if os.path.exists(model_path):
        warning = WarningModel(model_path, config_path)
        print("\n[OK] 预警模型已就绪")
        # 示例
        sample = warning.predict_risk(0.9, 0.6, 0.7)
        print(f"  示例: entity=0.9, demand=0.6, event=0.7 → risk={sample['risk_level']}, prob={sample['probability']:.4f}")
    else:
        print("\n[WARN] 预警模型未就绪（需先运行Step 6训练）")

    # ===== 匹配系统 =====
    if len(matched_df) > 0:
        matcher = MatchingSystem(matched_df)
        print("[OK] 匹配系统已就绪")
    else:
        print("[WARN] 匹配系统无数据")

    elapsed = time.time() - t0
    print(f"\nStep 8 完成！耗时: {elapsed:.0f}秒")


if __name__ == "__main__":
    main()
