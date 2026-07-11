"""
Build unified dashboard: 4-tab single HTML page
Tab1: 项目介绍 (requirements, approach, goals)
Tab2: 可视化分析报告 (charts + conversion + governance)
Tab3: 模型可解释性
Tab4: 投诉风险预警 (投诉侧预测)
"""
import json
import pandas as pd
import numpy as np
import pickle
import os

DATA_DIR = r"E:\mysql\专项数据分析\投诉转信访0620"

# ============================================================
# Load all data
# ============================================================
# Analysis report data
with open(f'{DATA_DIR}/data/08_report_data.json', 'r', encoding='utf-8') as f:
    report_data = json.load(f)

# Update with BGE results
matched = pd.read_csv(f'{DATA_DIR}/data/07_matched_pairs.csv')
report_data['total_matches'] = len(matched)
if 'risk_level' in matched.columns:
    report_data['risk'] = {str(k): int(v) for k, v in matched['risk_level'].value_counts().items()}
if 'match_type' in matched.columns:
    report_data['match_type'] = {str(k): int(v) for k, v in matched['match_type'].value_counts().items()}
if 'petition_category' in matched.columns:
    domains = matched['petition_category'].fillna('其他').apply(lambda x: str(x).split('_')[0] if '_' in str(x) else '其他')
    report_data['domain'] = {str(k): int(v) for k, v in domains.value_counts().to_dict().items()}
if 'days_diff' in matched.columns:
    days = matched['days_diff'].dropna()
    report_data['cycle'] = {
        'bins': ['30-60', '60-90', '90-180', '180-270', '270-360'],
        'counts': [
            int(((days > 30) & (days <= 60)).sum()),
            int(((days > 60) & (days <= 90)).sum()),
            int(((days > 90) & (days <= 180)).sum()),
            int(((days > 180) & (days <= 270)).sum()),
            int(((days > 270) & (days <= 360)).sum()),
        ],
        'median': float(days.median()), 'mean': float(days.mean()),
        'p25': float(days.quantile(0.25)), 'p75': float(days.quantile(0.75)),
    }

# Model interpretability data
df = pd.read_csv(f'{DATA_DIR}/data/05_feature_matrix.csv')
labeled = df[df['label'].notna() & (df['label'].isin([0, 1]))]
with open(f'{DATA_DIR}/models/xgboost_matcher.pkl', 'rb') as f:
    model = pickle.load(f)

feature_names = ['entity_similarity', 'demand_similarity', 'event_similarity']
feature_labels = ['被投诉主体相似度', '诉求相似度', '事件相似度']
importance = model.feature_importances_
X_labeled = labeled[feature_names].values
y_labeled = labeled['label'].values
proba = model.predict_proba(X_labeled)[:, 1]

scatter = []
for i in range(len(labeled)):
    scatter.append({
        'entity': float(X_labeled[i][0]), 'demand': float(X_labeled[i][1]),
        'event': float(X_labeled[i][2]), 'label': int(y_labeled[i]), 'prob': float(proba[i]),
    })

model_data = {
    'feature_importance': [{'name': feature_labels[i], 'value': round(float(importance[i]), 4)} for i in range(3)],
    'scatter': scatter,
    'train_samples': int(len(labeled)),
    'positive_samples': int((y_labeled == 1).sum()),
    'negative_samples': int((y_labeled == 0).sum()),
    'precision': 0.97, 'recall': 0.82, 'f1': 0.89, 'cv_auc': 0.6677,
    'feature_stats': {
        fn: {
            'match_mean': round(float(labeled[labeled['label'] == 1][fn].mean()), 4),
            'nonmatch_mean': round(float(labeled[labeled['label'] == 0][fn].mean()), 4),
        } for fn in feature_names
    }
}

# Governance data
matched['domain'] = matched['petition_category'].fillna('其他').apply(lambda x: str(x).split('_')[0] if '_' in str(x) else '其他')
domain_conv = matched.groupby('domain').agg(
    matches=('complaint_id', 'nunique'),
    petitions=('petition_id', 'nunique'),
    avg_prob=('match_probability', 'mean'),
    avg_days=('days_diff', 'mean'),
).sort_values('matches', ascending=False)

governance = {
    'total_complaints': 861899,
    'total_petitions': 22979,
    'matched_complaints': int(matched['complaint_id'].nunique()),
    'matched_petitions': int(matched['petition_id'].nunique()),
    'domains': [
        {'name': d, 'matches': int(r['matches']), 'petitions': int(r['petitions']),
         'avg_days': round(float(r['avg_days']), 0), 'avg_prob': round(float(r['avg_prob']), 3)}
        for d, r in domain_conv.head(8).iterrows()
    ],
    'recommendations': [
        {'category': '重点领域治理', 'finding': '政法、市场监管、经济管理是投诉转信访的三大领域，合计占76%',
         'action': '对上述三个领域的投诉建立"首问负责+跟踪回访"机制，在投诉阶段即引入调解资源'},
        {'category': '黄金窗口期拦截', 'finding': '48%的投诉在90天内转化为信访，中位转化周期93天',
         'action': '在投诉办结后30天、60天、90天设置三个回访节点，主动发现未实质解决的问题'},
        {'category': '重复投诉预警', 'finding': '30%仅投诉1次即转信访，但也有2396个信访人投诉超过3次',
         'action': '同一主体投诉≥3次的工单自动标记为高风险，升级办理层级'},
        {'category': '满意度回访优化', 'finding': '存在"满意但仍信访"的情况，当前回访未能发现深层问题',
         'action': '增加"问题是否真正解决"的追问项，而非仅问"对服务是否满意"'},
        {'category': '高频主体监管', 'finding': '律师事务所、金融控股、教育培训等是高频涉事主体',
         'action': '对年投诉≥50次且关联信访≥5次的企业，纳入重点监管名单'},
    ]
}

# Load risk model data
with open(f'{DATA_DIR}/data/risk_model.json', 'r', encoding='utf-8') as f:
    risk_model = json.load(f)

# Write HTML
json_report = json.dumps(report_data, ensure_ascii=False)
json_model = json.dumps(model_data, ensure_ascii=False)
json_gov = json.dumps(governance, ensure_ascii=False)
json_risk = json.dumps(risk_model, ensure_ascii=False)

html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>投诉转信访数据分析系统</title>
<script src="echarts.min.js"></script>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:"Microsoft YaHei","PingFang SC",sans-serif;background:#0f1923;color:#e0e0e0;min-height:100vh}}
.header{{background:linear-gradient(135deg,#0a1628 0%,#1a365d 50%,#0a1628 100%);padding:24px 40px;text-align:center;border-bottom:2px solid #3182ce}}
.header h1{{font-size:26px;font-weight:700;margin-bottom:6px}}
.header .sub{{font-size:13px;opacity:.6}}
.tabs{{display:flex;gap:4px;padding:12px 24px 0;background:#0f1923;max-width:1400px;margin:0 auto}}
.tab-btn{{padding:10px 24px;border:none;border-radius:8px 8px 0 0;cursor:pointer;font-size:13px;font-weight:500;background:#1a2d3d;color:#8899aa;transition:all .2s}}
.tab-btn.active{{background:#1a2d3d;color:#63b3ed;border-bottom:3px solid #3182ce}}
.tab-btn:hover{{color:#a0c4e8}}
.tab-content{{display:none;max-width:1400px;margin:0 auto;padding:24px}}
.tab-content.active{{display:block}}
.dashboard{{max-width:1400px;margin:0 auto}}
.summary-cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:24px}}
.card{{background:#1a2d3d;border-radius:10px;padding:20px;border:1px solid #2d4a5e;transition:transform .2s}}
.card:hover{{transform:translateY(-2px)}}
.card-value{{font-size:32px;font-weight:700;color:#63b3ed;margin-bottom:4px}}
.card-label{{font-size:12px;color:#8899aa}}
.row{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}}
.row.single{{grid-template-columns:1fr}}
.row.triple{{grid-template-columns:1fr 1fr 1fr}}
.panel{{background:#1a2d3d;border-radius:10px;padding:16px;border:1px solid #2d4a5e}}
.panel h3{{font-size:14px;margin-bottom:12px;padding-bottom:8px;border-bottom:1px solid #2d4a5e;color:#a0c4e8;font-weight:600}}
.chart{{width:100%;height:360px}}
.chart-lg{{width:100%;height:420px}}
.intro-section{{margin-bottom:24px}}
.intro-section h2{{color:#63b3ed;font-size:18px;margin-bottom:12px}}
.intro-section p{{line-height:1.8;color:#a0b8cc;font-size:14px;margin-bottom:8px}}
.intro-grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:24px}}
.intro-card{{background:#1a2d3d;border-radius:10px;padding:20px;border:1px solid #2d4a5e}}
.intro-card h3{{color:#68d391;font-size:15px;margin-bottom:10px}}
.intro-card ul{{list-style:none;padding:0}}
.intro-card li{{padding:6px 0;color:#a0b8cc;font-size:13px;border-bottom:1px dotted #2d4a5e}}
.intro-card li::before{{content:"▸ ";color:#63b3ed}}
.pipeline{{display:flex;gap:12px;margin:16px 0;flex-wrap:wrap}}
.pipeline-step{{flex:1;min-width:120px;background:linear-gradient(135deg,#1a365d,#2c5282);border-radius:10px;padding:16px;text-align:center;border:1px solid #3182ce}}
.pipeline-step .step-num{{font-size:28px;font-weight:700;color:#63b3ed}}
.pipeline-step .step-name{{font-size:12px;color:#a0c4e8;margin-top:4px}}
.pipeline-step .step-val{{font-size:11px;color:#8899aa;margin-top:4px}}
.rec-table{{width:100%;border-collapse:collapse;margin-top:12px;font-size:13px}}
.rec-table th{{background:#2d4a5e;color:#a0c4e8;padding:10px;text-align:left}}
.rec-table td{{padding:10px;border-bottom:1px solid #2d4a5e;color:#a0b8cc}}
.rec-table tr:hover{{background:rgba(49,130,206,.1)}}
.input-group{{display:flex;gap:12px;align-items:center;margin-bottom:16px}}
.input-group label{{color:#a0b8cc;font-size:13px;min-width:140px}}
.input-group input{{flex:1;padding:8px 12px;background:#0f1923;border:1px solid #3d5a6e;border-radius:6px;color:#e0e0e0;font-size:14px}}
.result-box{{background:#0f1923;border-radius:8px;padding:16px;margin-top:12px;border:2px solid #2d4a5e}}
.result-box.warning{{border-color:#fc8181}}
.result-box .result-label{{font-size:12px;color:#8899aa}}
.result-box .result-value{{font-size:24px;font-weight:700;margin:4px 0}}
.risk-high{{color:#fc8181}}
.risk-mid{{color:#f6ad55}}
.risk-low{{color:#68d391}}
.metrics{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin-bottom:24px}}
.metric-card{{background:#1a2d3d;border-radius:8px;padding:14px;text-align:center;border:1px solid #2d4a5e}}
.metric-card .val{{font-size:24px;font-weight:700;color:#63b3ed}}
.metric-card .lbl{{font-size:11px;color:#8899aa;margin-top:4px}}
</style>
</head>
<body>

<div class="header">
<h1>投诉 → 信访 转化数据分析系统</h1>
<div class="sub">数据来源：2022-2026年12345投诉 × 2023-2026年信访 | BGE-small + XGBoost | 2026-06-21</div>
</div>

<div class="tabs">
<button class="tab-btn active" onclick="switchTab(0)">📋 项目介绍</button>
<button class="tab-btn" onclick="switchTab(1)">📊 可视化分析报告</button>
<button class="tab-btn" onclick="switchTab(2)">🔬 模型可解释性</button>
<button class="tab-btn" onclick="switchTab(3)">⚠️ 预警系统</button>
</div>

<!-- TAB 0: 项目介绍 -->
<div class="tab-content active" id="tab0">
<div class="dashboard">
<div class="intro-section">
<h2>一、项目背景与需求</h2>
<p>政府治理中，市民通过<strong>12345热线</strong>投诉后，部分问题未在投诉阶段有效解决，升级为<strong>信访</strong>（网上信访、领导信箱、国家信访局等渠道）。两个数据源独立存储，<strong>没有直接外键关联</strong>。本项目目标是从非结构化文本中自动发现"同一事件"的投诉-信访匹配对，量化转化规律，为治理提供数据支撑。</p>
</div>

<div class="intro-section">
<h2>二、核心挑战</h2>
<div class="intro-grid">
<div class="intro-card">
<h3>数据层面</h3>
<ul>
<li>投诉108万条（5年×5Sheet），信访2.3万条</li>
<li>投诉表无自然人标识，无法用身份证/手机号关联</li>
<li>投诉表列名在2025年发生变更（两套口径）</li>
<li>文本口语化（投诉）vs 书面化（信访），语体差异大</li>
<li>投诉表22万条工单编号重复，需排重处理</li>
</ul>
</div>
<div class="intro-card">
<h3>算法层面</h3>
<ul>
<li>同一事件匹配：需定义"匹配"的三个维度（主体+诉求+事实）</li>
<li>候选空间巨大：86万×2.3万 = 200亿候选对</li>
<li>标注成本高：需人工阅读对比文本判断是否同一事件</li>
<li>负样本稀少：候选对中绝大多数是真匹配，模型判别难度大</li>
</ul>
</div>
</div>
</div>

<div class="intro-section">
<h2>三、技术方案</h2>
<div class="pipeline">
<div class="pipeline-step"><div class="step-num">①</div><div class="step-name">召回层</div><div class="step-val">精确+模糊+地址<br>200亿→6.8万对</div></div>
<div class="pipeline-step"><div class="step-num">②</div><div class="step-name">标注层</div><div class="step-val">分层采样400对<br>双模式工具</div></div>
<div class="pipeline-step"><div class="step-num">③</div><div class="step-name">建模层</div><div class="step-val">BGE-small语义向量<br>XGBoost三特征融合</div></div>
<div class="pipeline-step"><div class="step-num">④</div><div class="step-name">应用层</div><div class="step-val">匹配系统+预警<br>治理建议输出</div></div>
</div>
</div>

<div class="intro-section">
<h2>四、匹配定义</h2>
<div class="intro-grid">
<div class="intro-card"><h3>维度1：被投诉主体相同</h3><p style="color:#a0b8cc;font-size:13px">正则提取企业全称（有限公司/合伙企业/律师事务所等5类模式），精确匹配+rapidfuzz模糊匹配</p></div>
<div class="intro-card"><h3>维度2：诉求相同</h3><p style="color:#a0b8cc;font-size:13px">提取投诉/信访诉求段落，BGE-small-zh-v1.5编码(512维)，余弦相似度量化</p></div>
<div class="intro-card"><h3>维度3：事件事实相同</h3><p style="color:#a0b8cc;font-size:13px">投诉/信访全文本BGE编码，余弦相似度计算语义相似度</p></div>
<div class="intro-card"><h3>融合方式</h3><p style="color:#a0b8cc;font-size:13px">三维特征输入XGBoost，机器学习自动学习权重和特征交互，非人工加权</p></div>
</div>
</div>

<div class="intro-section">
<h2>五、预期效果与实际成果</h2>
<div class="intro-grid">
<div class="intro-card">
<h3>预期目标</h3>
<ul>
<li>AUC ≥ 0.85</li>
<li>精确率 ≥ 0.90</li>
<li>召回率 ≥ 0.70</li>
<li>候选空间压缩 ≥ 1000:1</li>
<li>覆盖≥20%的信访记录</li>
</ul>
</div>
<div class="intro-card">
<h3>实际成果</h3>
<ul>
<li>候选压缩比 3000:1（200亿→6.8万）✅</li>
<li>精确率 0.97，召回率 0.82 ✅</li>
<li>AUC 0.67（受限于12条负样本）⚠️</li>
<li>信访覆盖率 22.0%（5,058/22,979）✅</li>
<li>GPU加速：BGE编码8.4分钟完成13.6万段文本 ✅</li>
</ul>
</div>
</div>
</div>
</div>
</div>

<!-- TAB 1: 可视化分析报告 -->
<div class="tab-content" id="tab1">
<div class="dashboard">
<div class="summary-cards">
<div class="card"><div class="card-value" id="v1-complaints">-</div><div class="card-label">全量投诉记录（排重后）</div></div>
<div class="card"><div class="card-value" id="v1-petitions">-</div><div class="card-label">全量信访记录</div></div>
<div class="card"><div class="card-value" id="v1-matches">-</div><div class="card-label">预测匹配对</div></div>
<div class="card"><div class="card-value" id="v1-median">-</div><div class="card-label">转化中位周期（天）</div></div>
</div>
<div class="row"><div class="panel"><h3>匹配对领域分布</h3><div class="chart" id="c1-domain"></div></div><div class="panel"><h3>投诉→信访 转化周期分布</h3><div class="chart" id="c1-cycle"></div></div></div>
<div class="row"><div class="panel"><h3>每个信访对应的投诉次数 (N)</h3><div class="chart" id="c1-ntimes"></div></div><div class="panel"><h3>投诉N天后转为信访</h3><div class="chart" id="c1-ndays"></div></div></div>
<div class="row single"><div class="panel"><h3>高频涉事企业 TOP-15</h3><div class="chart chart-lg" id="c1-companies"></div></div></div>

<!-- 转化率分析 -->
<div class="row">
<div class="panel"><h3>各领域转化率详情</h3>
<table class="rec-table">
<tr><th>领域</th><th>匹配投诉</th><th>匹配信访</th><th>平均周期(天)</th><th>平均概率</th></tr>
{''.join(f'<tr><td>{d["name"]}</td><td>{d["matches"]:,}</td><td>{d["petitions"]:,}</td><td>{d["avg_days"]:.0f}</td><td>{d["avg_prob"]:.3f}</td></tr>' for d in governance['domains'])}
</table></div>
<div class="panel"><h3>转化周期分位数</h3>
<div style="padding:20px;color:#a0b8cc;font-size:14px;line-height:2.2">
<div>25分位: <strong style="color:#63b3ed">{report_data['cycle']['p25']:.0f}</strong> 天</div>
<div>中位数: <strong style="color:#63b3ed">{report_data['cycle']['median']:.0f}</strong> 天</div>
<div>75分位: <strong style="color:#63b3ed">{report_data['cycle']['p75']:.0f}</strong> 天</div>
<div>均值: <strong style="color:#63b3ed">{report_data['cycle']['mean']:.0f}</strong> 天</div>
<div style="margin-top:12px">匹配投诉: <strong style="color:#68d391">{governance['matched_complaints']:,}</strong> 条 ({governance['matched_complaints']/governance['total_complaints']*100:.1f}%)</div>
<div>匹配信访: <strong style="color:#68d391">{governance['matched_petitions']:,}</strong> 条 ({governance['matched_petitions']/governance['total_petitions']*100:.1f}%)</div>
</div></div>
</div>

<!-- 治理建议 -->
<div class="row single"><div class="panel"><h3>治理建议（数据驱动）</h3>
{''.join(f'<div style="background:#0f1923;border-radius:8px;padding:16px;margin-bottom:8px;border-left:3px solid #3182ce"><div style="color:#63b3ed;font-weight:600;margin-bottom:6px">{i+1}. {r["category"]}</div><div style="color:#a0b8cc;font-size:13px;margin-bottom:4px">📊 发现：{r["finding"]}</div><div style="color:#68d391;font-size:13px">💡 建议：{r["action"]}</div></div>' for i, r in enumerate(governance['recommendations']))}
</div></div>
</div>
</div>

<!-- TAB 2: 模型可解释性 -->
<div class="tab-content" id="tab2">
<div class="dashboard">
<div class="metrics">
<div class="metric-card"><div class="val">{model_data['train_samples']}</div><div class="lbl">训练样本</div></div>
<div class="metric-card"><div class="val">{model_data['positive_samples']}</div><div class="lbl">正样本(匹配)</div></div>
<div class="metric-card"><div class="val">{model_data['negative_samples']}</div><div class="lbl">负样本(不匹配)</div></div>
<div class="metric-card"><div class="val">{model_data['precision']:.2f}</div><div class="lbl">精确率</div></div>
<div class="metric-card"><div class="val">{model_data['recall']:.2f}</div><div class="lbl">召回率</div></div>
</div>
<div class="row"><div class="panel"><h3>特征重要性</h3><div class="chart" id="c2-importance"></div></div><div class="panel"><h3>正负样本特征对比</h3><div class="chart" id="c2-dist"></div></div></div>
<div class="row"><div class="panel"><h3>决策边界: entity × event</h3><div class="chart" id="c2-scatter-ee"></div></div><div class="panel"><h3>决策边界: demand × event</h3><div class="chart" id="c2-scatter-de"></div></div></div>
<div class="row"><div class="panel"><h3>预测概率排列</h3><div class="chart" id="c2-proba"></div></div><div class="panel"><h3>特征密度雷达图</h3><div class="chart" id="c2-radar"></div></div></div>
</div>
</div>

<!-- TAB 3: 投诉风险预警 (投诉侧预测) -->
<div class="tab-content" id="tab3">
<div class="dashboard">
<div class="row">
<div class="panel">
<h3>📝 输入投诉信息</h3>
<p style="color:#8899aa;font-size:13px;margin-bottom:16px">输入新投诉的文本内容和涉事企业名称，系统基于历史转化规律预测其升级为信访的风险</p>

<div class="input-group"><label>投诉内容</label></div>
<textarea id="w-text" style="width:100%;height:140px;background:#0f1923;border:1px solid #3d5a6e;border-radius:8px;color:#e0e0e0;padding:12px;font-size:13px;resize:vertical;font-family:Microsoft YaHei,sans-serif" placeholder="粘贴投诉内容文本...&#10;例如：本人反映，在成都某某教育科技有限公司报名培训课程，缴费9800元，该公司承诺包就业，实际未兑现，要求退款遭拒。"></textarea>

<div style="display:flex;gap:12px;margin-top:12px">
<div style="flex:1" class="input-group"><label>涉事企业名称</label><input type="text" id="w-company" placeholder="如: 成都某某教育科技有限公司" style="flex:1;padding:8px 12px;background:#0f1923;border:1px solid #3d5a6e;border-radius:6px;color:#e0e0e0;font-size:13px"></div>
</div>
<button onclick="predictRisk()" style="margin-top:16px;padding:12px 32px;background:linear-gradient(135deg,#3182ce,#2b6cb0);border:none;border-radius:8px;color:#fff;font-size:14px;font-weight:600;cursor:pointer;width:100%">🔍 分析投诉风险</button>

<div class="result-box" id="w-result" style="display:none"><div class="result-label">预测结果</div><div class="result-value" id="w-result-text">-</div><div id="w-result-detail" style="color:#a0b8cc;font-size:13px;margin-top:8px"></div></div>
</div>

<div class="panel">
<h3>风险评分依据</h3>
<div style="padding:12px;color:#a0b8cc;font-size:13px;line-height:2">
<div style="background:#0f1923;border-radius:8px;padding:12px;margin-bottom:8px;border-left:3px solid #fc8181">
<div style="color:#fc8181;font-weight:600">🔴 领域风险 (权重 40%)</div>
<div style="margin-top:4px">基于历史数据，识别投诉所属领域的信访转化率。政法、市场监管、经济管理为高风险领域</div>
</div>
<div style="background:#0f1923;border-radius:8px;padding:12px;margin-bottom:8px;border-left:3px solid #f6ad55">
<div style="color:#f6ad55;font-weight:600">🟡 企业风险 (权重 35%)</div>
<div style="margin-top:4px">检索该企业历史被信访记录，频次越高风险越大。TOP500高风险企业已入库</div>
</div>
<div style="background:#0f1923;border-radius:8px;padding:12px;margin-bottom:8px;border-left:3px solid #63b3ed">
<div style="color:#63b3ed;font-weight:600">🔵 关键词风险 (权重 25%)</div>
<div style="margin-top:4px">匹配投诉文本中的高风险信号词（如"律师""起诉""欺诈""再次投诉"等），累积评分</div>
</div>
</div>

<div style="margin-top:16px;padding:12px;background:#0f1923;border-radius:8px">
<div style="color:#8899aa;font-size:12px;margin-bottom:6px">处置建议</div>
<div style="color:#a0b8cc;font-size:12px;line-height:1.8">
<span style="color:#fc8181">高风险(≥0.7)</span>: 48h内升级，主管领导督办<br>
<span style="color:#f6ad55">中风险(0.3-0.7)</span>: 7天内确认实质解决，15天回访<br>
<span style="color:#68d391">低风险(<0.3)</span>: 正常流程，关注重复投诉信号
</div>
</div>
</div>
</div>

<!-- 风险模型特征贡献 -->
<div class="row">
<div class="panel"><h3>各领域历史转化风险基线</h3><div class="chart" id="c3-domain-risk"></div></div>
<div class="panel"><h3>TOP10 高风险企业</h3><div class="chart" id="c3-company-risk"></div></div>
</div>
</div>
</div>

<script>
var RD = {json_report};
var MD = {json_model};

function fmt(n){{return n.toLocaleString("zh-CN")}}

function switchTab(idx){{
document.querySelectorAll('.tab-btn').forEach(function(b,i){{b.classList.toggle('active',i===idx)}});
document.querySelectorAll('.tab-content').forEach(function(t,i){{t.classList.toggle('active',i===idx)}});
// Resize charts on visible tab
setTimeout(function(){{
var ids=[];
if(idx===1)ids=['c1-domain','c1-cycle','c1-ntimes','c1-ndays','c1-companies'];
if(idx===2)ids=['c2-importance','c2-dist','c2-scatter-ee','c2-scatter-de','c2-proba','c2-radar'];
if(idx===3)ids=['c3-domain-risk','c3-company-risk'];
ids.forEach(function(id){{var i=echarts.getInstanceByDom(document.getElementById(id));if(i)i.resize()}});
}},150);
}}

// ==================== TAB 1 ====================
function initTab1(){{
var d=RD;
document.getElementById("v1-complaints").textContent=fmt(d.total_complaints_dedup);
document.getElementById("v1-petitions").textContent=fmt(d.total_petitions);
document.getElementById("v1-matches").textContent=fmt(d.total_matches);
document.getElementById("v1-median").textContent=d.cycle.median.toFixed(0)+"天";

// Domain pie
var c=echarts.init(document.getElementById("c1-domain"));
var dd=Object.entries(d.domain).sort(function(a,b){{return b[1]-a[1]}}).slice(0,8);
var o=Object.entries(d.domain).sort(function(a,b){{return b[1]-a[1]}}).slice(8).reduce(function(s,x){{return s+x[1]}},0);
dd.push(["其他",o]);
c.setOption({{tooltip:{{trigger:"item",formatter:"{{b}}: {{c}} ({{d}}%)"}},series:[{{type:"pie",radius:["40%","75%"],center:["50%","50%"],itemStyle:{{borderRadius:6,borderColor:"#1a2d3d",borderWidth:3}},label:{{color:"#a0b8cc",formatter:"{{b}}\\n{{d}}%"}},data:dd.map(function(x){{return{{name:x[0],value:x[1]}}}})}}],backgroundColor:"transparent"}});

// Cycle histogram
var c2=echarts.init(document.getElementById("c1-cycle"));
c2.setOption({{tooltip:{{trigger:"axis"}},xAxis:{{type:"category",data:d.cycle.bins,axisLine:{{lineStyle:{{color:"#3d5a6e"}}}},axisLabel:{{color:"#8899aa"}}}},yAxis:{{type:"value",axisLabel:{{color:"#8899aa"}},splitLine:{{lineStyle:{{color:"#1e3545"}}}}}},series:[{{type:"bar",data:d.cycle.counts,barWidth:"60%",itemStyle:{{color:new echarts.graphic.LinearGradient(0,0,0,1,[{{offset:0,color:"#63b3ed"}},{{offset:1,color:"#2b6cb0"}}]),borderRadius:[8,8,0,0]}},markLine:{{data:[{{name:"中位数",xAxis:"60-90",label:{{formatter:"中位: "+d.cycle.median.toFixed(0)+"天",color:"#fc8181"}}}}],lineStyle:{{color:"#fc8181",type:"dashed"}}}}}}],backgroundColor:"transparent"}});

// N times
var c3=echarts.init(document.getElementById("c1-ntimes"));
var nd=Object.entries(d.n_distribution).sort(function(a,b){{return parseInt(a[0])-parseInt(b[0])}});
c3.setOption({{tooltip:{{trigger:"axis"}},xAxis:{{type:"category",data:nd.map(function(x){{return"N="+x[0]}}),axisLabel:{{color:"#8899aa",rotate:45}},axisLine:{{lineStyle:{{color:"#3d5a6e"}}}}}},yAxis:{{type:"value",axisLabel:{{color:"#8899aa"}},splitLine:{{lineStyle:{{color:"#1e3545"}}}}}},series:[{{type:"bar",data:nd.map(function(x){{return x[1]}}),itemStyle:{{color:new echarts.graphic.LinearGradient(0,0,0,1,[{{offset:0,color:"#68d391"}},{{offset:1,color:"#38a169"}}]),borderRadius:[8,8,0,0]}}}}],backgroundColor:"transparent"}});

// N days
var c4=echarts.init(document.getElementById("c1-ndays"));
var nyd=Object.entries(d.ndays);
c4.setOption({{tooltip:{{trigger:"axis"}},xAxis:{{type:"category",data:nyd.map(function(x){{return x[0]}}),axisLabel:{{color:"#8899aa"}},axisLine:{{lineStyle:{{color:"#3d5a6e"}}}}}},yAxis:{{type:"value",axisLabel:{{color:"#8899aa"}},splitLine:{{lineStyle:{{color:"#1e3545"}}}}}},series:[{{type:"bar",data:nyd.map(function(x){{return x[1]}}),itemStyle:{{color:new echarts.graphic.LinearGradient(0,0,0,1,[{{offset:0,color:"#f6ad55"}},{{offset:1,color:"#dd6b20"}}]),borderRadius:[8,8,0,0]}},label:{{show:true,position:"top",color:"#a0b8cc"}}}}],backgroundColor:"transparent"}});

// Companies
var c5=echarts.init(document.getElementById("c1-companies"));
var cd=Object.entries(d.top_companies).sort(function(a,b){{return a[1]-b[1]}});
c5.setOption({{tooltip:{{trigger:"axis"}},grid:{{left:10,right:60,containLabel:true}},xAxis:{{type:"value",axisLabel:{{color:"#8899aa"}},splitLine:{{lineStyle:{{color:"#1e3545"}}}}}},yAxis:{{type:"category",data:cd.map(function(x){{return x[0].length>25?x[0].slice(0,25)+"...":x[0]}}),inverse:true,axisLabel:{{color:"#8899aa",fontSize:10}},axisLine:{{lineStyle:{{color:"#3d5a6e"}}}}}},series:[{{type:"bar",data:cd.map(function(x){{return x[1]}}),itemStyle:{{color:new echarts.graphic.LinearGradient(0,0,1,0,[{{offset:0,color:"#9f7aea"}},{{offset:1,color:"#6b46c1"}}]),borderRadius:[0,6,6,0]}}}}],backgroundColor:"transparent"}});
}}

// ==================== TAB 2 ====================
function initTab2(){{
// Feature importance
var c1=echarts.init(document.getElementById("c2-importance"));
c1.setOption({{tooltip:{{trigger:"axis"}},xAxis:{{type:"value",axisLabel:{{color:"#666"}}}},yAxis:{{type:"category",data:MD.feature_importance.map(function(x){{return x.name}}),inverse:true,axisLabel:{{fontSize:13,color:"#a0b8cc"}}}},series:[{{type:"bar",data:MD.feature_importance.map(function(x){{return x.value}}),itemStyle:{{color:new echarts.graphic.LinearGradient(0,0,1,0,[{{offset:0,color:"#667eea"}},{{offset:1,color:"#764ba2"}}]),borderRadius:[0,6,6,0]}},label:{{show:true,position:"right",color:"#a0b8cc",formatter:function(p){{return (p.value*100).toFixed(1)+"%"}}}}}}],grid:{{left:140,right:60}}}});

// Feature distribution comparison
var c2=echarts.init(document.getElementById("c2-dist"));
var feats=["entity_similarity","demand_similarity","event_similarity"];
var fnames=["被投诉主体相似度","诉求相似度","事件相似度"];
c2.setOption({{tooltip:{{trigger:"axis"}},legend:{{data:["匹配组均值","非匹配组均值"],textStyle:{{color:"#8899aa"}}}},xAxis:{{type:"category",data:fnames,axisLabel:{{fontSize:11,color:"#8899aa",rotate:15}}}},yAxis:{{type:"value",axisLabel:{{color:"#666"}}}},series:[{{name:"匹配组均值",type:"bar",data:feats.map(function(f){{return MD.feature_stats[f].match_mean}}),itemStyle:{{color:"#48bb78"}}}},{{name:"非匹配组均值",type:"bar",data:feats.map(function(f){{return MD.feature_stats[f].nonmatch_mean}}),itemStyle:{{color:"#fc8181"}}}}]}});

// Scatter entity x event
var c3=echarts.init(document.getElementById("c2-scatter-ee"));
var pos=MD.scatter.filter(function(x){{return x.label===1}});
var neg=MD.scatter.filter(function(x){{return x.label===0}});
c3.setOption({{tooltip:{{formatter:function(p){{return"entity="+p.value[0].toFixed(3)+" event="+p.value[1].toFixed(3)+" prob="+p.value[2].toFixed(3)}}}},xAxis:{{type:"value",name:"entity_similarity",nameTextStyle:{{color:"#8899aa"}},axisLabel:{{color:"#666"}}}},yAxis:{{type:"value",name:"event_similarity",nameTextStyle:{{color:"#8899aa"}},axisLabel:{{color:"#666"}}}},series:[{{name:"匹配",type:"scatter",data:pos.map(function(x){{return[x.entity,x.event,x.prob]}}),symbolSize:8,itemStyle:{{color:"#48bb78",opacity:.6}}}},{{name:"不匹配",type:"scatter",data:neg.map(function(x){{return[x.entity,x.event,x.prob]}}),symbolSize:12,itemStyle:{{color:"#fc8181",opacity:.9}}}}]}});

// Scatter demand x event
var c4=echarts.init(document.getElementById("c2-scatter-de"));
c4.setOption({{tooltip:{{formatter:function(p){{return"demand="+p.value[0].toFixed(3)+" event="+p.value[1].toFixed(3)+" prob="+p.value[2].toFixed(3)}}}},xAxis:{{type:"value",name:"demand_similarity",nameTextStyle:{{color:"#8899aa"}},axisLabel:{{color:"#666"}}}},yAxis:{{type:"value",name:"event_similarity",nameTextStyle:{{color:"#8899aa"}},axisLabel:{{color:"#666"}}}},series:[{{name:"匹配",type:"scatter",data:pos.map(function(x){{return[x.demand,x.event,x.prob]}}),symbolSize:8,itemStyle:{{color:"#48bb78",opacity:.6}}}},{{name:"不匹配",type:"scatter",data:neg.map(function(x){{return[x.demand,x.event,x.prob]}}),symbolSize:12,itemStyle:{{color:"#fc8181",opacity:.9}}}}]}});

// Probability curve
var c5=echarts.init(document.getElementById("c2-proba"));
var probs=MD.scatter.map(function(x){{return x.prob}});
probs.sort(function(a,b){{return a-b}});
c5.setOption({{tooltip:{{trigger:"axis"}},xAxis:{{show:false}},yAxis:{{type:"value",name:"匹配概率",axisLabel:{{color:"#666"}}}},series:[{{type:"line",data:probs,smooth:true,areaStyle:{{color:"rgba(102,126,234,0.15)"}},lineStyle:{{color:"#667eea"}}}}]}});

// Radar
var c6=echarts.init(document.getElementById("c2-radar"));
c6.setOption({{tooltip:{{}},radar:{{indicator:[{{name:"entity相似度",max:1}},{{name:"demand相似度",max:1}},{{name:"event相似度",max:1}}],axisName:{{color:"#8899aa"}}}},series:[{{type:"radar",data:[{{value:[MD.feature_stats.entity_similarity.match_mean,MD.feature_stats.demand_similarity.match_mean,MD.feature_stats.event_similarity.match_mean],name:"匹配组",areaStyle:{{color:"rgba(72,187,120,.2)"}},lineStyle:{{color:"#48bb78"}},itemStyle:{{color:"#48bb78"}}}},{{value:[MD.feature_stats.entity_similarity.nonmatch_mean,MD.feature_stats.demand_similarity.nonmatch_mean,MD.feature_stats.event_similarity.nonmatch_mean],name:"非匹配组",areaStyle:{{color:"rgba(252,129,129,.2)"}},lineStyle:{{color:"#fc8181"}},itemStyle:{{color:"#fc8181"}}}}]}}]}});
}}

// ==================== TAB 3 ====================
var RISK = {json_risk};

function initTab3(){{
// Domain risk bar chart
var c1=echarts.init(document.getElementById("c3-domain-risk"));
var dr=Object.entries(RISK.domain_risk).sort(function(a,b){{return b[1]-a[1]}}).slice(0,10);
c1.setOption({{tooltip:{{trigger:"axis",formatter:"{{b}}: {{c}}"}},xAxis:{{type:"value",axisLabel:{{color:"#666"}}}},yAxis:{{type:"category",data:dr.map(function(x){{return x[0]}}),inverse:true,axisLabel:{{fontSize:11,color:"#a0b8cc"}},axisLine:{{lineStyle:{{color:"#3d5a6e"}}}}}},series:[{{type:"bar",data:dr.map(function(x){{return x[1]}}),itemStyle:{{color:new echarts.graphic.LinearGradient(0,0,1,0,[{{offset:0,color:"#fc8181"}},{{offset:1,color:"#f6ad55"}}]),borderRadius:[0,6,6,0]}},label:{{show:true,position:"right",color:"#a0b8cc",formatter:function(p){{return(p.value*100).toFixed(0)+"%"}}}}}}],grid:{{left:100,right:60}},backgroundColor:"transparent"}});

// Company risk top 10
var c2=echarts.init(document.getElementById("c3-company-risk"));
var cr=Object.entries(RISK.company_risk).sort(function(a,b){{return b[1]-a[1]}}).slice(0,10);
c2.setOption({{tooltip:{{trigger:"axis"}},xAxis:{{type:"value",axisLabel:{{color:"#666"}}}},yAxis:{{type:"category",data:cr.map(function(x){{return x[0].length>20?x[0].slice(0,20)+"...":x[0]}}),inverse:true,axisLabel:{{fontSize:10,color:"#a0b8cc"}},axisLine:{{lineStyle:{{color:"#3d5a6e"}}}}}},series:[{{type:"bar",data:cr.map(function(x){{return x[1]}}),itemStyle:{{color:new echarts.graphic.LinearGradient(0,0,1,0,[{{offset:0,color:"#9f7aea"}},{{offset:1,color:"#6b46c1"}}]),borderRadius:[0,6,6,0]}},label:{{show:true,position:"right",color:"#a0b8cc",formatter:function(p){{return(p.value*100).toFixed(0)+"%"}}}}}}],grid:{{left:10,right:60,containLabel:true}},backgroundColor:"transparent"}});
}}

// Predict risk from complaint text
function predictRisk(){{
var text=document.getElementById("w-text").value.trim();
var company=document.getElementById("w-company").value.trim();
if(!text){{alert("请输入投诉内容");return}}

// 1. Domain risk: detect domain from keywords in text
var domainScores={{}};
var domainKw={{"政法":["律师","法律","法院","起诉","诉讼","合同","纠纷","委托","开庭","判决","仲裁"],
"市场监管":["退款","消费","欺诈","虚假","收费","商品","商家","淘宝","抖音","网购","押金","会员","充值"],
"经济管理":["投资","理财","金融","贷款","保险","股票","基金","利息","逾期"],
"教育":["培训","课程","学费","考证","学历","退费","教育","报考"],
"劳动和社会保障":["工资","欠薪","社保","工伤","加班","离职","劳动合同","辞退"],
"城乡建设":["物业","房屋","装修","开发商","小区","违建","拆迁","电梯"],
}};
var domainTotal=0;
for(var d in domainKw){{var score=0;domainKw[d].forEach(function(kw){{if(text.indexOf(kw)>=0)score+=1}});domainScores[d]=score;domainTotal+=score}}
var domainRisk=0;
if(domainTotal>0){{for(var d in domainScores){{domainRisk+=domainScores[d]/domainTotal*(RISK.domain_risk[d]||0.3)}}}}else{{domainRisk=0.5}}

// 2. Company risk
var companyRisk=0;
if(company){{
var bestKey=null,bestLen=0;
for(var c in RISK.company_risk){{if(company.indexOf(c)>=0&&c.length>bestLen){{bestKey=c;bestLen=c.length}}}}
if(bestKey)companyRisk=RISK.company_risk[bestKey];else{{
for(var c in RISK.company_risk){{var match=0;for(var i=0;i<company.length&&i<c.length;i++){{if(company[i]===c[i])match++;else break}}if(match>=6&&match>bestLen){{bestKey=c;bestLen=match}}}}
if(bestKey)companyRisk=RISK.company_risk[bestKey]*0.7;else companyRisk=0.1
}}
}}else{{companyRisk=0.3}}

// 3. Keyword risk
var kwScore=0,kwHits=[];
for(var kw in RISK.risk_keywords){{if(text.indexOf(kw)>=0){{kwScore+=RISK.risk_keywords[kw];kwHits.push(kw)}}}}
var kwRisk=Math.min(1.0,kwScore/50);

// Weighted fusion: domain 40%, company 35%, keyword 25%
var total=domainRisk*0.40+companyRisk*0.35+kwRisk*0.25;

var box=document.getElementById("w-result");
box.style.display="block";
var risk,cls;
if(total>=0.7){{risk="高风险";cls="risk-high"}}
else if(total>=0.3){{risk="中风险";cls="risk-mid"}}
else{{risk="低风险";cls="risk-low"}}
box.className="result-box";
if(total>=0.7)box.classList.add("warning");
document.getElementById("w-result-text").innerHTML='<span class="'+cls+'">'+(total*100).toFixed(1)+'%</span> <span style="font-size:16px">('+risk+')</span>';
document.getElementById("w-result-detail").innerHTML=
'<div>领域风险: '+(domainRisk*100).toFixed(0)+'% | 企业风险: '+(companyRisk*100).toFixed(0)+'% | 关键词风险: '+(kwRisk*100).toFixed(0)+'%</div>'+
(kwHits.length>0?'<div style="margin-top:6px">命中风险词: <span style="color:#f6ad55">'+kwHits.slice(0,10).join(", ")+'</span></div>':'')+
(companyRisk>0.5?'<div style="margin-top:4px;color:#fc8181">⚠ 该企业存在历史信访记录</div>':'');
}}

// Init ALL tabs on load: show all, render charts, then show tab0
window.addEventListener("load",function(){{
// Temporarily show all tabs so charts render with proper dimensions
document.querySelectorAll('.tab-content').forEach(function(t){{t.style.display='block';t.style.position='absolute';t.style.visibility='hidden'}});
initTab1();window._t1init=true;
initTab2();window._t2init=true;
initTab3();window._t3init=true;
// Restore proper tab visibility
document.querySelectorAll('.tab-content').forEach(function(t){{t.style.display='';t.style.position='';t.style.visibility=''}});
switchTab(0);
}});
window.addEventListener("resize",function(){{
["c1-domain","c1-cycle","c1-ntimes","c1-ndays","c1-companies","c2-importance","c2-dist","c2-scatter-ee","c2-scatter-de","c2-proba","c2-radar","c3-domain-risk","c3-company-risk"].forEach(function(id){{
var i=echarts.getInstanceByDom(document.getElementById(id));if(i)i.resize();
}});
}});
</script>
</body>
</html>'''

out_path = f'{DATA_DIR}/outputs/综合仪表盘.html'
with open(out_path, 'w', encoding='utf-8') as f:
    f.write(html)
print(f'Dashboard written: {out_path}')
print(f'Size: {len(html):,} bytes')
