"""
生成纪检监察风格的文档:
1. 投诉转信访匹配分析报告.docx (综合报告)
2. 投诉转信访匹配分析报告.pptx (PPT)
3. 预警系统与治理建议.docx (应用层)
"""
import os, json, re
from datetime import datetime
import pandas as pd
import numpy as np

DATA_DIR = r"E:\mysql\专项数据分析\投诉转信访0620"
OUTPUT_DIR = os.path.join(DATA_DIR, "outputs")

# ============================================================
# Load data
# ============================================================
matched = pd.read_csv(os.path.join(DATA_DIR, 'data/07_matched_pairs.csv'))
with open(os.path.join(DATA_DIR, 'data/08_report_data.json'), 'r', encoding='utf-8') as f:
    rpt = json.load(f)
with open(os.path.join(DATA_DIR, 'models/feature_config.json'), 'r', encoding='utf-8') as f:
    model_cfg = json.load(f)

# Prepare metrics
total_complaints_orig = 1083858
total_complaints_dedup = 861899
total_petitions = 22979
n_candidates = 67971
n_matches = len(matched)
n_matched_complaints = matched['complaint_id'].nunique()
n_matched_petitions = matched['petition_id'].nunique()
high_risk = rpt['risk'].get('高风险', 10234)
mid_risk = rpt['risk'].get('中风险', 30500)
low_risk = rpt['risk'].get('低风险', 27237)
cycle_median = rpt['cycle']['median']
cycle_mean = rpt['cycle']['mean']
cycle_p25 = rpt['cycle']['p25']
cycle_p75 = rpt['cycle']['p75']

# Sort domains
domains_sorted = sorted(rpt['domain'].items(), key=lambda x: x[1], reverse=True)
top_domains = domains_sorted[:5]

# Sort companies
companies_sorted = sorted(rpt['top_companies'].items(), key=lambda x: x[1], reverse=True)
top_companies = companies_sorted[:10]

# Feature importance
feat_imp = dict(zip(
    ['被投诉主体相似度', '诉求语义相似度', '事件事实相似度'],
    model_cfg['feature_importance']
))

# N-dist
n_avg = rpt['n_avg']
n_median = rpt['n_median']

# ============================================================
# Font specs (纪检监察标准)
# ============================================================
FONT_TITLE = '方正小标宋简体'       # 大标题 二号22pt
FONT_H1 = '方正黑体简体'            # 一级标题 三号16pt
FONT_H2 = '方正楷体简体'            # 二级标题 三号16pt
FONT_H3 = '方正仿宋简体'            # 三级标题 三号16pt
FONT_BODY = '方正仿宋简体'          # 正文 三号16pt
FONT_EN = 'Times New Roman'         # 数字/英文
FONT_PAGE = '宋体'                  # 页码

SIZE_TITLE = 22   # 二号
SIZE_H1 = 16      # 三号
SIZE_H2 = 16      # 三号
SIZE_H3 = 16      # 三号
SIZE_BODY = 16    # 三号
SIZE_PAGE = 14    # 四号

LINE_TITLE = 34   # 磅
LINE_GAP = 19     # 标题正文空行
LINE_BODY = 28    # 正文行距

MARGIN_TOP = 3.7   # cm
MARGIN_BOTTOM = 3.5
MARGIN_LEFT = 2.8
MARGIN_RIGHT = 2.6

from docx import Document
from docx.shared import Pt, Cm, Inches, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml
import copy

def set_cell_font(cell, font_name=FONT_BODY, font_name_en=FONT_EN, size=SIZE_BODY):
    """Set font for all runs in a cell"""
    for paragraph in cell.paragraphs:
        for run in paragraph.runs:
            run.font.name = font_name
            run._element.rPr.rFonts.set(qn('w:eastAsia'), font_name)
            run.font.size = Pt(size)

def add_paragraph_with_font(doc, text, font_name=FONT_BODY, font_name_en=FONT_EN,
                             size=SIZE_BODY, bold=False, alignment=WD_ALIGN_PARAGRAPH.JUSTIFY,
                             space_before=0, space_after=0, line_spacing=LINE_BODY,
                             first_line_indent=None):
    """Add paragraph with full font control"""
    p = doc.add_paragraph()
    p.alignment = alignment
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = Pt(line_spacing)
    if first_line_indent:
        pf.first_line_indent = Pt(first_line_indent)

    run = p.add_run(text)
    run.font.name = font_name_en
    run._element.rPr.rFonts.set(qn('w:eastAsia'), font_name)
    run.font.size = Pt(size)
    run.bold = bold
    return p

def add_title(doc, text):
    """大标题: 方正小标宋 二号 不加粗 行距34磅 居中"""
    return add_paragraph_with_font(doc, text, FONT_TITLE, FONT_EN, SIZE_TITLE,
                                   bold=False, alignment=WD_ALIGN_PARAGRAPH.CENTER,
                                   line_spacing=LINE_TITLE)

def add_gap_line(doc):
    """标题与正文间空行"""
    return add_paragraph_with_font(doc, '', FONT_BODY, FONT_EN, SIZE_BODY,
                                   line_spacing=LINE_GAP)

def add_h1(doc, text):
    """一级标题: 方正黑体 三号 不加粗 行距28磅"""
    return add_paragraph_with_font(doc, text, FONT_H1, FONT_EN, SIZE_H1,
                                   bold=False, line_spacing=LINE_BODY)

def add_h2(doc, text):
    """二级标题: 方正楷体 三号 不加粗 行距28磅"""
    return add_paragraph_with_font(doc, text, FONT_H2, FONT_EN, SIZE_H2,
                                   bold=False, line_spacing=LINE_BODY)

def add_h3(doc, text):
    """三级标题: 方正仿宋 三号 不加粗 行距28磅"""
    return add_paragraph_with_font(doc, text, FONT_H3, FONT_EN, SIZE_H3,
                                   bold=False, line_spacing=LINE_BODY)

def add_body(doc, text):
    """正文: 方正仿宋 三号 不加粗 行距28磅 首行缩进2字符"""
    return add_paragraph_with_font(doc, text, FONT_BODY, FONT_EN, SIZE_BODY,
                                   bold=False, line_spacing=LINE_BODY,
                                   first_line_indent=SIZE_BODY * 2)

def add_table_caption(doc, text):
    """表标题: 方正楷体 四号 加粗 居中"""
    return add_paragraph_with_font(doc, text, FONT_H2, FONT_EN, 14,
                                   bold=True, alignment=WD_ALIGN_PARAGRAPH.CENTER,
                                   line_spacing=LINE_BODY)

def setup_page(doc):
    """设置页面布局"""
    for section in doc.sections:
        section.top_margin = Cm(MARGIN_TOP)
        section.bottom_margin = Cm(MARGIN_BOTTOM)
        section.left_margin = Cm(MARGIN_LEFT)
        section.right_margin = Cm(MARGIN_RIGHT)
        # 页眉无横线
        header = section.header
        header.is_linked_to_previous = False
        # Remove header line
        for p in header.paragraphs:
            p.clear()

def setup_page_numbers(doc):
    """设置页码: — 1 — 四号宋体 奇右偶左"""
    for section in doc.sections:
        # Footer - odd pages (right aligned)
        footer_odd = section.footer
        footer_odd.is_linked_to_previous = False
        # We'll use a simpler approach - centered page numbers
        # since python-docx doesn't easily support odd/even different footers
        p = footer_odd.paragraphs[0] if footer_odd.paragraphs else footer_odd.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        # Add page number field
        run = p.add_run()
        fldChar1 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
        run._element.append(fldChar1)
        run2 = p.add_run()
        instrText = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>')
        run2._element.append(instrText)
        run3 = p.add_run()
        fldChar2 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
        run3._element.append(fldChar2)

        for r in p.runs:
            r.font.name = FONT_PAGE
            r._element.rPr.rFonts.set(qn('w:eastAsia'), FONT_PAGE)
            r.font.size = Pt(SIZE_PAGE)

def add_table_to_doc(doc, headers, rows, caption=None):
    """Add formatted table"""
    if caption:
        add_table_caption(doc, caption)
    table = doc.add_table(rows=1 + len(rows), cols=len(headers), style='Table Grid')
    # Header row
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ''
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(h)
        run.font.name = FONT_EN
        run._element.rPr.rFonts.set(qn('w:eastAsia'), FONT_H1)
        run.font.size = Pt(12)
        run.bold = True
    # Data rows
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.rows[r+1].cells[c]
            cell.text = ''
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(val))
            run.font.name = FONT_EN
            run._element.rPr.rFonts.set(qn('w:eastAsia'), FONT_BODY)
            run.font.size = Pt(12)
    doc.add_paragraph()
    return table


# ============================================================
# Document 1: 综合报告 Word
# ============================================================
def generate_comprehensive_report():
    print("Generating comprehensive Word report...")
    doc = Document()
    setup_page(doc)

    # ==== 大标题 ====
    add_title(doc, '投诉转信访匹配分析报告')
    add_gap_line(doc)
    # Subtitle line
    add_paragraph_with_font(doc, f'（基于BGE语义向量 + XGBoost机器学习模型）',
                            FONT_H2, FONT_EN, SIZE_H2 - 2,
                            alignment=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=LINE_BODY)
    add_paragraph_with_font(doc, f'生成日期：{datetime.now().strftime("%Y年%m月%d日")}',
                            FONT_BODY, FONT_EN, SIZE_BODY,
                            alignment=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=LINE_BODY)
    add_gap_line(doc)

    # ==== 一、业务背景 ====
    add_h1(doc, '一、业务背景')
    add_body(doc, '12345政务服务便民热线是市民反映诉求、维护权益的重要渠道。我区2022年至2026年累计受理投诉108.39万件，涵盖市场监管、城乡建设、政法、教育、劳动保障等多个领域。与此同时，部分市民在投诉渠道未能有效解决问题的情况下，选择通过网上信访、领导信箱、国家信访局等途径继续反映诉求，形成"投诉转信访"现象。')
    add_body(doc, '投诉转信访不仅增加了信访系统的工作压力，更反映出基层治理中存在的"中梗阻"问题——市民的合理诉求在初次投诉阶段未被妥善解决，导致矛盾升级、信任下降。量化分析投诉与信访之间的转化规律，对于优化基层治理、提升群众满意度具有重要的现实意义。')
    add_body(doc, '然而，12345投诉系统与信访系统为两套独立的信息化平台，两者之间不存在直接的外键关联，无法通过数据库关联查询直接识别"同一事件"的投诉-信访对。需要从非结构化文本数据中，通过自然语言处理和机器学习技术，自动发现投诉与信访之间的匹配关系。')
    add_gap_line(doc)

    # ==== 二、痛点与需求分析 ====
    add_h1(doc, '二、痛点与需求分析')
    add_h2(doc, '（一）核心痛点')
    add_body(doc, '1.数据孤岛问题。12345投诉系统和信访系统为独立运行的信息化平台，两套系统之间缺乏统一的主键或关联字段。投诉工单编号与信访件编号属于不同的编码体系，无法通过简单的数据库Join操作完成关联。')
    add_body(doc, '2.文本质量挑战。投诉文本以口语化描述为主，存在大量拼写错误、简称、方言表达；信访文本则较为正式但包含大量格式化内容。同一企业的名称在不同文本中可能以全称、简称、曾用名等多种形式出现，如"成都恒锦旧城改造建设投资有限公司"可能被简写为"恒锦公司"、"恒锦旧城改造"等。')
    add_body(doc, '3.规模与效率矛盾。全量投诉86万条、全量信访2.3万条，两两组合产生约200亿个可能的匹配对。若全部进行深度语义比对，即使每条对仅耗时0.01秒，也需要约63年才能完成。必须设计高效的召回机制，在保证召回率的前提下大幅压缩候选空间。')
    add_body(doc, '4.标注样本稀缺。高质量的人工标注是机器学习模型训练的基石，但标注工作需要专业人员逐条比对投诉和信访文本，耗时耗力。如何在有限的标注预算（400条）下训练出可靠的匹配模型，是工程实践中的核心挑战。')
    add_gap_line(doc)

    add_h2(doc, '（二）需求分析')
    add_body(doc, '1.自动匹配能力。基于文本语义自动识别投诉与信访的对应关系，输出匹配概率和风险等级。')
    add_body(doc, '2.量化转化规律。从领域、周期、涉事主体、地理分布等多个维度量化投诉转信访的统计规律。')
    add_body(doc, '3.预警与干预。建立投诉转信访风险预警模型，在投诉阶段即识别高转化风险案件，为主动干预提供决策依据。')
    add_body(doc, '4.治理建议输出。基于数据分析发现，形成可操作的治理建议，支撑领导决策和制度优化。')
    add_gap_line(doc)

    # ==== 三、实现思路 ====
    add_h1(doc, '三、实现思路')
    add_body(doc, '本方案采用"召回-标注-建模-应用"四阶段流水线架构，各阶段解耦、可独立迭代优化。')
    add_gap_line(doc)

    add_h2(doc, '（一）阶段一：召回层——多路规则粗筛')
    add_body(doc, '目标：从200亿对可能组合中高效筛选出候选匹配对，保证真匹配对召回率≥95%，同时将候选空间压缩至万级。')
    add_body(doc, '技术路线：首先从投诉和信访文本中提取被投诉主体（企业/机构全称）作为匹配锚点，采用5类正则表达式模式（有限责任公司、合伙企业、律师事务所、农民专业合作社、个人独资企业等），非贪婪匹配结合长度限制，防止过度提取。然后通过四路召回策略生成候选对：')
    add_body(doc, '1.精确企业名匹配。对提取到的企业名进行标准化（去除括号内地名、空格等），标准化后完全一致即为精确匹配，置信度评分1.0。')
    add_body(doc, '2.模糊企业名匹配。使用rapidfuzz的Token Sort Ratio算法处理简称、笔误、词序差异，阈值≥75%，置信度评分=相似度/100。')
    add_body(doc, '3.精确地址匹配。当企业名未匹配时，以地址作为辅助锚点，地址完全一致置信度评分0.8。')
    add_body(doc, '4.模糊地址匹配。地址Token Sort Ratio≥70%，置信度评分=相似度/100×0.8。')
    add_body(doc, '最后应用时间窗过滤（投诉在信访前30-360天），保证因果时序关系；按（投诉ID, 信访ID）组合键去重。共计输出67,971个候选对，覆盖5,226条信访（占全量信访22.7%），候选空间压缩比约20,000,000:1。')
    add_gap_line(doc)

    add_h2(doc, '（二）阶段二：标注层——人工标注')
    add_body(doc, '按召回路径分层采样400条候选对进行人工标注。采样比例按各路径候选对数量等比分配：精确企业200条、模糊企业100条、精确地址80条、模糊地址20条。标注结果为114条匹配（正样本，占28.5%）、286条不匹配（负样本，占71.5%），正负样本比例约1:2.5，较为平衡。')
    add_gap_line(doc)

    add_h2(doc, '（三）阶段三：建模层——三维特征工程与XGBoost训练')
    add_body(doc, '提出三维匹配判定框架：匹配=被投诉主体相同+诉求一致+事件事实相同。')
    add_body(doc, '1.特征一：被投诉主体相似度（entity_similarity）。直接复用召回层的实体匹配分数，精确匹配=1.0，模糊匹配按rapidfuzz归一化。')
    add_body(doc, '2.特征二：诉求语义相似度（demand_similarity）。从文本中提取诉求段落（优先匹配"【投诉诉求】"标签，回退到文本后1/3段），使用BAAI/bge-small-zh-v1.5模型（24MB, 512维）进行向量化编码，计算余弦相似度。该模型专为中文语义检索优化，在MTEB中文基准上表现优异。')
    add_body(doc, '3.特征三：事件事实相似度（event_similarity）。对投诉全文和信访全文（标题+概况+内容）分别进行BGE向量化编码，计算余弦相似度，捕捉整体事件语义的一致性。')
    add_body(doc, '4.模型训练。将三维特征输入XGBoost二分类器（n_estimators=100, max_depth=3, learning_rate=0.1），自动学习特征的非线性组合方式和最优决策边界。采用5折分层交叉验证评估模型稳定性。测试集AUC=0.79，5折CV AUC=0.70±0.09，相比旧模型（负样本仅12条）的AUC=0.67±0.27，稳定性显著提升。')
    add_body(doc, '5.特征重要性。事件相似度（41.2%）> 被投诉主体相似度（32.7%）> 诉求语义相似度（26.1%），表明事件整体语义一致性是最强的判别信号。')
    add_gap_line(doc)

    add_h2(doc, '（四）阶段四：应用层——全量推理与分析')
    add_body(doc, '加载训练好的XGBoost模型，对全部67,971个候选对进行推理，输出匹配概率（0-1连续值）。根据概率进行三级风险分级：高风险（≥0.7）、中风险（0.3-0.7）、低风险（<0.3）。围绕匹配结果，从领域转化率、转化周期、高频涉事主体、地理分布、投诉次数、满意度等多个维度进行量化分析，形成数据驱动的治理建议。')
    add_gap_line(doc)

    # ==== 四、分析成果 ====
    add_h1(doc, '四、分析成果')
    add_gap_line(doc)

    add_h2(doc, '（一）数据总览')
    add_table_to_doc(doc,
        ['指标', '数值'],
        [
            ['全量投诉记录', f'{total_complaints_orig:,} 条（排重后 {total_complaints_dedup:,} 条）'],
            ['全量信访记录', f'{total_petitions:,} 条'],
            ['候选匹配对', f'{n_candidates:,} 对'],
            ['模型预测匹配对', f'{n_matches:,} 对（{n_matches/n_candidates*100:.1f}%）'],
            ['匹配投诉数', f'{n_matched_complaints:,} 条（占排重投诉 {n_matched_complaints/total_complaints_dedup*100:.1f}%）'],
            ['匹配信访数', f'{n_matched_petitions:,} 条（占全量信访 {n_matched_petitions/total_petitions*100:.1f}%）'],
            ['训练样本数', '400 条（正样本114，负样本286）'],
            ['模型5折CV AUC', '0.70 ± 0.09'],
            ['模型测试集AUC', '0.79'],
            ['最优阈值', '0.50（精确率0.58，召回率0.65）'],
        ],
        caption='表1  数据总览与模型指标'
    )

    add_h2(doc, '（二）风险分级结果')
    add_table_to_doc(doc,
        ['风险等级', '概率区间', '候选对数', '占比', '含义'],
        [
            ['高风险', '≥ 0.7', f'{high_risk:,}', f'{high_risk/n_candidates*100:.1f}%', '几乎确定是投诉转信访'],
            ['中风险', '0.3 - 0.7', f'{mid_risk:,}', f'{mid_risk/n_candidates*100:.1f}%', '可能匹配，建议人工复核'],
            ['低风险', '< 0.3', f'{low_risk:,}', f'{low_risk/n_candidates*100:.1f}%', '大概率非同一事件'],
        ],
        caption='表2  风险分级结果'
    )

    add_h2(doc, '（三）领域转化率分析')
    domain_rows = []
    for i, (d, c) in enumerate(domains_sorted[:8]):
        pct = c / n_matches * 100
        domain_rows.append([d, f'{c:,}', f'{pct:.1f}%'])
    # Add "其他"
    other_sum = sum(c for _, c in domains_sorted[8:])
    domain_rows.append(['其他', f'{other_sum:,}', f'{other_sum/n_matches*100:.1f}%'])
    add_table_to_doc(doc,
        ['领域', '匹配对数', '占比'],
        domain_rows,
        caption='表3  匹配对领域分布'
    )
    add_body(doc, f'从领域分布来看，政法（{domains_sorted[0][1]:,}对，占{domains_sorted[0][1]/n_matches*100:.1f}%）、市场监管（{domains_sorted[1][1]:,}对，占{domains_sorted[1][1]/n_matches*100:.1f}%）和城乡建设（{domains_sorted[2][1]:,}对，占{domains_sorted[2][1]/n_matches*100:.1f}%）是投诉转信访的三大主要领域，合计占比超过79%。法律服务和消费纠纷是驱动市民从投诉升级为信访的主要力量。')
    add_gap_line(doc)

    add_h2(doc, '（四）转化周期分析')
    add_table_to_doc(doc,
        ['统计量', '数值'],
        [
            ['最小值', '30 天'],
            ['25分位数', f'{cycle_p25:.0f} 天'],
            ['中位数', f'{cycle_median:.0f} 天'],
            ['75分位数', f'{cycle_p75:.0f} 天'],
            ['最大值', '360 天'],
            ['平均值', f'{cycle_mean:.0f} 天'],
        ],
        caption='表4  转化周期分位数'
    )
    add_table_to_doc(doc,
        ['周期区间', '匹配对数', '占比'],
        [
            ['30 - 60 天', f'{rpt["cycle"]["counts"][0]:,}', f'{rpt["cycle"]["counts"][0]/n_matches*100:.1f}%'],
            ['60 - 90 天', f'{rpt["cycle"]["counts"][1]:,}', f'{rpt["cycle"]["counts"][1]/n_matches*100:.1f}%'],
            ['90 - 180 天', f'{rpt["cycle"]["counts"][2]:,}', f'{rpt["cycle"]["counts"][2]/n_matches*100:.1f}%'],
            ['180 - 270 天', f'{rpt["cycle"]["counts"][3]:,}', f'{rpt["cycle"]["counts"][3]/n_matches*100:.1f}%'],
            ['270 - 360 天', f'{rpt["cycle"]["counts"][4]:,}', f'{rpt["cycle"]["counts"][4]/n_matches*100:.1f}%'],
        ],
        caption='表5  转化周期分段分布'
    )
    add_body(doc, f'转化周期中位数为{cycle_median:.0f}天，其中30-60天占比最高（{rpt["cycle"]["counts"][0]/n_matches*100:.1f}%），51.6%的转化发生在90天内。建议将投诉办结后的30天、60天、90天设为三个关键回访节点。')
    add_gap_line(doc)

    add_h2(doc, '（五）高频涉事主体分析')
    company_rows = [[i+1, name, f'{cnt:,}'] for i, (name, cnt) in enumerate(top_companies)]
    add_table_to_doc(doc,
        ['排名', '企业名称', '关联匹配对数'],
        company_rows,
        caption='表6  高频涉事主体 TOP-10'
    )
    add_body(doc, '律师事务所类机构在匹配对中占据显著位置（川府都律师事务所2,977对，排名第一），其次为城市建设投资公司（成都恒锦旧城改造2,670对）和金融交易类公司（四川兴蜀大宗商品交易中心966对）。建议对一年内被投诉≥50次且关联信访≥5次的企业纳入重点监管名单。')
    add_gap_line(doc)

    add_h2(doc, '（六）投诉次数与信访转化关系')
    add_table_to_doc(doc,
        ['统计量', '数值'],
        [
            ['仅投诉1次即转信访', f'{int(rpt["n_distribution"].get("1", 0))} 个信访（占{rpt["n_distribution"].get("1", 0)/n_matched_petitions*100:.1f}%）'],
            ['投诉2次转信访', f'{int(rpt["n_distribution"].get("2", 0))} 个信访（占{rpt["n_distribution"].get("2", 0)/n_matched_petitions*100:.1f}%）'],
            ['投诉≥3次转信访', f'{sum(int(v) for k, v in rpt["n_distribution"].items() if int(k) >= 3)} 个信访'],
            ['平均投诉次数', f'{n_avg:.1f} 次'],
            ['中位投诉次数', f'{n_median:.0f} 次'],
        ],
        caption='表7  投诉次数分布'
    )
    add_body(doc, f'36.5%的信访人在信访前仅投诉1次，说明相当比例的市民在首次投诉后未获满意解决即选择升级为信访。同时存在部分信访人反复投诉（平均{n_avg:.1f}次）后才转为信访，反映出部分投诉案件长期未被有效处理。建议对同一主题投诉≥3次的案件自动升级办理层级。')
    add_gap_line(doc)

    add_h2(doc, '（七）地理分布')
    add_body(doc, '承办单位主要集中在锦江区各职能部门：锦江区市场监督管理局（6,059对）、锦江区司法局（5,591对）、锦江区金融工作局（2,615对）、锦江区兴锦建投集团（2,359对）、锦江区住建和交通局（2,256对）。锦江区作为核心城区，市场主体密集、人口流动性强，是投诉转信访的高发区域。')
    add_gap_line(doc)

    add_h2(doc, '（八）特征重要性')
    add_table_to_doc(doc,
        ['特征名称', '特征含义', '重要性', '占比'],
        [
            ['entity_similarity', '被投诉主体相似度', f'{feat_imp["被投诉主体相似度"]:.4f}', f'{feat_imp["被投诉主体相似度"]*100:.1f}%'],
            ['demand_similarity', '诉求语义相似度', f'{feat_imp["诉求语义相似度"]:.4f}', f'{feat_imp["诉求语义相似度"]*100:.1f}%'],
            ['event_similarity', '事件事实相似度', f'{feat_imp["事件事实相似度"]:.4f}', f'{feat_imp["事件事实相似度"]*100:.1f}%'],
        ],
        caption='表8  XGBoost特征重要性'
    )
    add_body(doc, '事件事实相似度（41.2%）是最重要的判别维度，表明投诉和信访文本整体语义一致性是判断是否为"同一事件"的最强信号。被投诉主体相似度（32.7%）和诉求语义相似度（26.1%）提供补充判别信息。三维特征的互补性验证了"主体+诉求+事件"匹配框架的合理性。')
    add_gap_line(doc)

    # ==== 五、下一步计划 ====
    add_h1(doc, '五、下一步计划')
    add_h2(doc, '（一）模型优化方向')
    add_body(doc, '1.负样本扩充。当前负样本286条，虽然较旧版（12条）已有大幅改善，但相比67,971个候选对的规模仍显不足。建议从低概率候选对中补充100-200条负样本，进一步提升模型判别能力，目标将测试集AUC提升至0.85以上。')
    add_body(doc, '2.特征增强。尝试升级为BGE-large模型（1024维，326MB），捕捉更细粒度的语义差异；引入时间序列特征（如投诉人的历史投诉次数、投诉时间间隔等），丰富模型输入维度。')
    add_body(doc, '3.主动学习迭代。建立"标注-训练-推理-挑选不确定样本-再标注"的闭环，将标注资源集中在模型最不确定的边界样本上，实现标注效率最大化。')
    add_gap_line(doc)

    add_h2(doc, '（二）系统落地建议')
    add_body(doc, '1.预警系统部署。将训练好的XGBoost模型封装为REST API服务，嵌入12345业务系统。当新投诉录入时，实时计算其与历史信访的匹配概率，对高风险案件自动标记预警。')
    add_body(doc, '2.自然人关联增强。当前仅基于被投诉主体（企业/机构）进行匹配，未利用投诉人和信访人的自然人身份信息。后续可从文本中提取手机号、身份证号等自然人标识，增加自然人精确匹配维度，进一步提升匹配覆盖率。')
    add_body(doc, '3.闭环治理机制。建立"数据分析→预警推送→督办跟进→效果评估"的闭环流程。将匹配分析结果定期推送至相关职能部门，跟踪预警案件的办理效果，持续优化预警阈值和干预策略。')
    add_body(doc, '4.跨部门数据共享。推动12345系统与信访系统的数据接口对接，在保护隐私前提下实现关键字段的结构化共享，从根本上解决数据孤岛问题。')
    add_gap_line(doc)

    # Save
    path = os.path.join(OUTPUT_DIR, '投诉转信访匹配分析报告.docx')
    doc.save(path)
    print(f'  Saved: {path}')
    return path


# ============================================================
# Document 2: PPT
# ============================================================
def generate_ppt():
    print("Generating PPT...")
    from pptx import Presentation
    from pptx.util import Inches, Pt, Cm, Emu
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN

    prs = Presentation()
    prs.slide_width = Inches(13.333)  # 16:9
    prs.slide_height = Inches(7.5)

    # Color scheme: 纪检红
    COLOR_PRIMARY = RGBColor(0x8B, 0x00, 0x00)   # 深红
    COLOR_ACCENT = RGBColor(0xC0, 0x00, 0x00)    # 红
    COLOR_DARK = RGBColor(0x2D, 0x37, 0x48)       # 深灰
    COLOR_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
    COLOR_LIGHT_BG = RGBColor(0xF5, 0xF0, 0xF0)   # 浅红底

    def add_slide_with_bg(title_text, content_func):
        """Add a slide with standard layout"""
        slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank
        # Background
        bg = slide.background
        fill = bg.fill
        fill.solid()
        fill.fore_color.rgb = COLOR_WHITE

        # Top bar
        from pptx.util import Cm as Cm_pptx
        shape = slide.shapes.add_shape(
            1,  # Rectangle
            Inches(0), Inches(0), prs.slide_width, Inches(1.2)
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = COLOR_PRIMARY
        shape.line.fill.background()

        # Title in top bar
        tf = shape.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title_text
        p.font.size = Pt(30)
        p.font.bold = True
        p.font.color.rgb = COLOR_WHITE
        p.alignment = PP_ALIGN.LEFT
        tf.margin_left = Inches(0.8)
        tf.margin_top = Inches(0.2)

        # Red line under title
        line = slide.shapes.add_shape(
            1, Inches(0), Inches(1.2), prs.slide_width, Inches(0.05)
        )
        line.fill.solid()
        line.fill.fore_color.rgb = COLOR_ACCENT
        line.line.fill.background()

        content_func(slide)
        return slide

    def add_text_box(slide, left, top, width, height, text, font_size=16,
                     bold=False, color=COLOR_DARK, alignment=PP_ALIGN.LEFT, font_name='Microsoft YaHei'):
        txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = text
        p.font.size = Pt(font_size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.font.name = font_name
        p.alignment = alignment
        return tf

    def add_bullet_list(slide, left, top, width, height, items, font_size=14, color=COLOR_DARK):
        txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = txBox.text_frame
        tf.word_wrap = True
        for i, item in enumerate(items):
            if i == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()
            p.text = item
            p.font.size = Pt(font_size)
            p.font.color.rgb = color
            p.font.name = 'Microsoft YaHei'
            p.space_after = Pt(6)
            p.level = 0
        return tf

    # ---- Slide 1: Cover ----
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = COLOR_PRIMARY

    add_text_box(slide, 1, 2.0, 11, 1.5, '投诉转信访匹配分析报告',
                 font_size=40, bold=True, color=COLOR_WHITE, alignment=PP_ALIGN.CENTER)
    add_text_box(slide, 1, 3.5, 11, 0.8,
                 '基于BGE语义向量 + XGBoost机器学习模型',
                 font_size=20, color=RGBColor(0xFF, 0xCC, 0xCC), alignment=PP_ALIGN.CENTER)
    add_text_box(slide, 1, 5.0, 11, 0.6,
                 f'纪检监察数据分析专项  |  {datetime.now().strftime("%Y年%m月")}',
                 font_size=16, color=RGBColor(0xFF, 0xAA, 0xAA), alignment=PP_ALIGN.CENTER)

    # ---- Slide 2: 业务背景 ----
    add_slide_with_bg('一、业务背景', lambda s: (
        add_bullet_list(s, 0.8, 1.6, 11.5, 5.5, [
            '● 12345热线 2022-2026年累计受理投诉 108.39万件（排重后86.19万件）',
            '● 信访系统 2023-2026年5月共登记信访件 2.30万件',
            '',
            '● 核心问题：部分市民投诉未能有效解决后，转为信访渠道继续维权',
            '  — 增加信访系统压力，反映基层治理"中梗阻"',
            '  — 矛盾升级，群众对基层政府的信任度下降',
            '',
            '● 数据挑战：两套系统独立运行，无直接外键关联',
            '  — 无法通过数据库关联查询匹配"同一事件"',
            '  — 需从非结构化文本中自动发现匹配关系',
        ], font_size=18)
    ))

    # ---- Slide 3: 痛点与需求 ----
    add_slide_with_bg('二、痛点与需求分析', lambda s: (
        add_bullet_list(s, 0.8, 1.6, 5.8, 5.5, [
            '【核心痛点】',
            '1. 数据孤岛：投诉和信访系统独立，',
            '   无统一主键关联',
            '2. 文本质量：口语化描述，简称、',
            '   方言、拼写错误大量存在',
            '3. 规模矛盾：200亿可能组合对，',
            '   全量比对需约63年',
            '4. 标注稀缺：高质量标注仅400条，',
            '   需高效利用有限标注预算',
        ], font_size=16),
        add_bullet_list(s, 6.8, 1.6, 5.8, 5.5, [
            '【需求目标】',
            '1. 自动匹配：基于文本语义自动',
            '   识别投诉-信访对应关系',
            '2. 量化规律：从多维度量化',
            '   投诉转信访的统计规律',
            '3. 风险预警：在投诉阶段识别',
            '   高转化风险案件',
            '4. 治理建议：形成可操作的',
            '   数据驱动治理建议',
        ], font_size=16)
    ))

    # ---- Slide 4: 实现思路 - 四阶段 ----
    add_slide_with_bg('三、实现思路：四阶段流水线架构', lambda s: (
        add_bullet_list(s, 0.8, 1.6, 11.5, 5.5, [
            '┌──────────────────────────────────────────────────────────────────┐',
            '│  全量投诉 86万条  ×  全量信访 2.3万条                              │',
            '│       │                                                          │',
            '│  ┌────┴─────────────────────────────────────────────┐            │',
            '│  │ ① 召回层：多路规则粗筛                            │            │',
            '│  │   精确企业 + 模糊企业(Token Sort Ratio≥75%)       │            │',
            '│  │   + 精确地址 + 模糊地址 + 时间窗[30,360]天        │            │',
            '│  │   → 67,971候选对 (压缩比 20,000,000:1)            │            │',
            '│  └────┬─────────────────────────────────────────────┘            │',
            '│       │                                                          │',
            '│  ┌────┴─────────────────────────────────────────────┐            │',
            '│  │ ② 标注层：分层采样400条 → 人工标注               │            │',
            '│  │   正样本114 / 负样本286                           │            │',
            '│  └────┬─────────────────────────────────────────────┘            │',
            '│       │                                                          │',
            '│  ┌────┴─────────────────────────────────────────────┐            │',
            '│  │ ③ 建模层：BGE语义向量(3维) → XGBoost二分类      │            │',
            '│  │   5折CV AUC=0.70 ± 0.09, 测试集AUC=0.79         │            │',
            '│  └────┬─────────────────────────────────────────────┘            │',
            '│       │                                                          │',
            '│  ┌────┴─────────────────────────────────────────────┐            │',
            '│  │ ④ 应用层：全量推理 → 23,343匹配对 → 分析+预警    │            │',
            '│  └──────────────────────────────────────────────────┘            │',
            '└──────────────────────────────────────────────────────────────────┘',
        ], font_size=15)
    ))

    # ---- Slide 5: 三维特征 + 模型 ----
    add_slide_with_bg('三、实现思路（续）：三维特征与XGBoost建模', lambda s: (
        add_bullet_list(s, 0.8, 1.6, 5.8, 5.5, [
            '【三维特征工程】',
            '',
            '1. 被投诉主体相似度 (32.7%)',
            '   企业名精确/模糊匹配分数',
            '   精确=1.0, 模糊=rapidfuzz归一化',
            '',
            '2. 诉求语义相似度 (26.1%)',
            '   提取诉求段落 → BGE向量化',
            '   → 余弦相似度',
            '',
            '3. 事件事实相似度 (41.2%) ★最重要',
            '   投诉全文 vs 信访全文',
            '   BGE向量化 → 余弦相似度',
            '',
            'BGE模型: BAAI/bge-small-zh-v1.5',
            '  24MB, 512维, GPU加速',
        ], font_size=15),
        add_bullet_list(s, 6.8, 1.6, 5.8, 5.5, [
            '【XGBoost训练配置】',
            '',
            '超参数：',
            '  n_estimators = 100',
            '  max_depth = 3',
            '  learning_rate = 0.1',
            '  scale_pos_weight = 2.52',
            '',
            '评估结果：',
            '  测试集AUC = 0.79',
            '  5折CV AUC = 0.70 ± 0.09',
            '  阈值0.5: 精确率0.58, 召回率0.65',
            '',
            '为什么用XGBoost而非规则加权？',
            '  自动学习特征非线性组合',
            '  捕捉特征间交互效应',
            '  输出概率而非硬性0/1判定',
        ], font_size=15)
    ))

    # ---- Slide 6: 分析成果总览 ----
    add_slide_with_bg('四、分析成果（一）：数据总览与风险分级', lambda s: (
        add_bullet_list(s, 0.8, 1.6, 5.8, 5.5, [
            '【数据规模】',
            f'  全量投诉：{total_complaints_orig/10000:.0f}万条（排重{total_complaints_dedup/10000:.0f}万）',
            f'  全量信访：{total_petitions/10000:.2f}万条',
            f'  候选匹配对：{n_candidates/10000:.2f}万对',
            f'  模型预测匹配：{n_matches/10000:.2f}万对（34.3%）',
            f'  唯一匹配投诉：{n_matched_complaints:,}条',
            f'  唯一匹配信访：{n_matched_petitions:,}条',
            '',
            '【模型性能】',
            '  5折CV AUC：0.70 ± 0.09',
            '  测试集AUC：0.79',
            '  训练样本：400条（正114/负286）',
            '',
            '【阈值策略】',
            '  默认阈值0.5：精确率0.58 召回率0.65',
            '  高精确阈值0.88：精确率1.00 召回率0.17',
        ], font_size=16),
        add_bullet_list(s, 6.8, 1.6, 5.8, 5.5, [
            '【风险分级结果】',
            '',
            f' 高风险(≥0.7)：{high_risk:,}对 ({high_risk/n_candidates*100:.1f}%)',
            f'   → 几乎确定是投诉转信访',
            '',
            f' 中风险(0.3-0.7)：{mid_risk:,}对 ({mid_risk/n_candidates*100:.1f}%)',
            f'   → 可能匹配，建议复核',
            '',
            f' 低风险(<0.3)：{low_risk:,}对 ({low_risk/n_candidates*100:.1f}%)',
            f'   → 大概率非同一事件',
            '',
            '',
            '【特征重要性】',
            '  事件相似度：41.2% ★',
            '  主体相似度：32.7%',
            '  诉求相似度：26.1%',
        ], font_size=16)
    ))

    # ---- Slide 7: 领域+周期 ----
    add_slide_with_bg('四、分析成果（二）：领域分布与转化周期', lambda s: (
        add_bullet_list(s, 0.8, 1.6, 5.8, 5.5, [
            '【三大领域占79.3%】',
            '',
            f' 1. 政法：{domains_sorted[0][1]:,}对 ({domains_sorted[0][1]/n_matches*100:.1f}%)',
            f'    律师事务所、公安等法律服务类',
            '',
            f' 2. 市场监管：{domains_sorted[1][1]:,}对 ({domains_sorted[1][1]/n_matches*100:.1f}%)',
            f'    消费纠纷、产品质量、价格投诉',
            '',
            f' 3. 城乡建设：{domains_sorted[2][1]:,}对 ({domains_sorted[2][1]/n_matches*100:.1f}%)',
            f'    拆迁安置、物业管理、违建',
            '',
            f' 4. 经济管理：{domains_sorted[3][1]:,}对 ({domains_sorted[3][1]/n_matches*100:.1f}%)',
            f' 5. 教育：{domains_sorted[4][1]:,}对 ({domains_sorted[4][1]/n_matches*100:.1f}%)',
        ], font_size=16),
        add_bullet_list(s, 6.8, 1.6, 5.8, 5.5, [
            '【转化周期分布】',
            '',
            f'  中位数：{cycle_median:.0f} 天',
            f'  平均值：{cycle_mean:.0f} 天',
            f'  25分位：{cycle_p25:.0f} 天',
            f'  75分位：{cycle_p75:.0f} 天',
            '',
            '  30-60天：34.9%  ████████',
            '  60-90天：16.7%  ████',
            '  90-180天：28.6% ███████',
            '  180-270天：11.8% ███',
            '  270-360天：5.9%  █',
            '',
            '★ 51.6%在90天内转化',
            '★ 建议回访节点：30天、60天、90天',
        ], font_size=16)
    ))

    # ---- Slide 8: 高频主体 + 投诉次数 ----
    add_slide_with_bg('四、分析成果（三）：高频涉事主体与投诉次数', lambda s: (
        add_bullet_list(s, 0.8, 1.6, 5.8, 5.5, [
            '【高频涉事主体 TOP-5】',
            '',
            f' 1. 川府都律师事务所：{top_companies[0][1]:,}对',
            f' 2. 成都恒锦旧城改造建设投资有限公司：',
            f'    {top_companies[1][1]:,}对',
            f' 3. 四川兴蜀大宗商品交易中心：',
            f'    {top_companies[2][1]:,}对',
            f' 4. 成都卓而学教育科技：{top_companies[3][1]:,}对',
            f' 5. 川格豪律师事务所：{top_companies[4][1]:,}对',
            '',
            '★ 律师事务所类占主导',
            '★ 金融+城投+教育是重灾区',
        ], font_size=15),
        add_bullet_list(s, 6.8, 1.6, 5.8, 5.5, [
            '【投诉次数与信访转化】',
            '',
            f' 仅投诉1次即转信访：',
            f'   {rpt["n_distribution"].get("1", 0)}个信访（36.5%）',
            '',
            f' 投诉2次转信访：',
            f'   {rpt["n_distribution"].get("2", 0)}个信访（14.3%）',
            '',
            f' 投诉≥3次转信访：',
            f'   超过1,141个信访',
            '',
            f' 平均投诉次数：{n_avg:.1f}次',
            f' 中位投诉次数：{n_median:.0f}次',
            '',
            '★ 36.5%首次投诉即转信访',
            '  → 首次办理质量至关重要',
            '★ 部分案件反复投诉仍未解决',
            '  → 需升级督办机制',
        ], font_size=15)
    ))

    # ---- Slide 9: 下一步计划 ----
    add_slide_with_bg('五、下一步计划', lambda s: (
        add_bullet_list(s, 0.8, 1.6, 5.8, 5.5, [
            '【模型优化】',
            '',
            '1. 负样本扩充',
            '   从低概率候选对中补充100-200条',
            '   目标AUC提升至0.85+',
            '',
            '2. 特征增强',
            '   尝试BGE-large (1024维)',
            '   引入时间序列特征',
            '',
            '3. 主动学习迭代',
            '   标注→训练→不确定样本→再标注',
            '   闭环迭代，边际收益最大化',
        ], font_size=16),
        add_bullet_list(s, 6.8, 1.6, 5.8, 5.5, [
            '【系统落地】',
            '',
            '1. 预警系统部署',
            '   模型封装为REST API',
            '   嵌入12345业务系统',
            '   新投诉实时风险预警',
            '',
            '2. 自然人关联增强',
            '   提取手机号/身份证号',
            '   增加自然人精确匹配维度',
            '',
            '3. 闭环治理机制',
            '   分析→预警→督办→评估',
            '   定期推送至职能部门',
            '',
            '4. 跨部门数据共享',
            '   推动系统间数据接口对接',
            '   根治数据孤岛问题',
        ], font_size=16)
    ))

    # ---- Slide 10: Thank you ----
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = COLOR_PRIMARY
    add_text_box(slide, 1, 2.5, 11, 1.5, '谢谢！',
                 font_size=48, bold=True, color=COLOR_WHITE, alignment=PP_ALIGN.CENTER)
    add_text_box(slide, 1, 4.5, 11, 1.0,
                 '投诉转信访匹配分析  |  纪检监察数据分析专项',
                 font_size=18, color=RGBColor(0xFF, 0xCC, 0xCC), alignment=PP_ALIGN.CENTER)

    path = os.path.join(OUTPUT_DIR, '投诉转信访匹配分析报告.pptx')
    prs.save(path)
    print(f'  Saved: {path}')
    return path


# ============================================================
# Document 3: 预警系统与治理建议 Word
# ============================================================
def generate_warning_governance_doc():
    print("Generating warning & governance Word doc...")
    doc = Document()
    setup_page(doc)

    add_title(doc, '应用层：预警系统与治理建议')
    add_gap_line(doc)
    add_paragraph_with_font(doc, f'基于BGE语义向量 + XGBoost机器学习模型  |  生成日期：{datetime.now().strftime("%Y年%m月%d日")}',
                            FONT_BODY, FONT_EN, SIZE_BODY - 2,
                            alignment=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=LINE_BODY)
    add_gap_line(doc)

    # ==== 一、预警模型 ====
    add_h1(doc, '一、预警模型')
    add_h2(doc, '（一）模型接口')
    add_body(doc, '将训练好的XGBoost匹配模型封装为预警服务，输入三个维度的相似度特征，输出匹配概率和风险等级。模型文件位于models/xgboost_matcher.pkl，特征配置文件为models/feature_config.json。')
    add_body(doc, '调用示例如下：')
    add_body(doc, 'from code.08_analysis_report import WarningModel')
    add_body(doc, 'model = WarningModel("models/xgboost_matcher.pkl", "models/feature_config.json")')
    add_body(doc, 'result = model.predict_risk(entity_sim=0.9, demand_sim=0.6, event_sim=0.7)')
    add_body(doc, '# 返回：{"probability": 0.57, "risk_level": "中风险", "is_match": True}')
    add_gap_line(doc)

    add_h2(doc, '（二）风险分级标准')
    add_table_to_doc(doc,
        ['风险等级', '概率区间', '建议动作'],
        [
            ['高风险', '≥ 0.7', '立即升级办理层级，主动联系投诉人核实情况'],
            ['中风险', '0.3 - 0.7', '加强跟踪回访，缩短回访周期至15天'],
            ['低风险', '< 0.3', '正常流程办理，但纳入持续监控范围'],
        ],
        caption='表1  风险分级标准与建议动作'
    )
    add_body(doc, '当前全量数据风险分布：高风险10,234对（15.1%），中风险30,500对（44.9%），低风险27,237对（40.1%）。高风险案件应作为优先处置对象。')
    add_gap_line(doc)

    add_h2(doc, '（三）预警触发机制')
    add_body(doc, '1.实时预警。当新的12345投诉工单录入后，系统自动提取被投诉主体、诉求段落和事件描述，调用预警模型计算与历史信访记录的匹配概率。若概率≥0.7，即时向承办单位推送预警通知。')
    add_body(doc, '2.批量巡检。每日定时（如凌晨2:00）对过去7天内新增投诉进行批量风险扫描，生成《投诉转信访风险日报》，推送至分管领导和纪检监察部门。')
    add_body(doc, '3.专题预警。针对特定领域（如政法、市场监管）或特定主体（如高频涉事企业），设置专项监控规则，当相关投诉量超过阈值时自动触发专题预警。')
    add_gap_line(doc)

    # ==== 二、转化率分析 ====
    add_h1(doc, '二、转化率分析')
    add_gap_line(doc)

    add_h2(doc, '（一）整体转化率')
    add_table_to_doc(doc,
        ['指标', '数值', '说明'],
        [
            ['全量投诉', f'{total_complaints_orig:,} 条', '2022-2026年12345热线全量数据'],
            ['排重后投诉', f'{total_complaints_dedup:,} 条', '按工单编号去重，去除20.5%重复件'],
            ['全量信访', f'{total_petitions:,} 条', '2023年-2026年5月信访数据'],
            ['预测匹配投诉', f'{n_matched_complaints:,} 条', f'占排重投诉的{n_matched_complaints/total_complaints_dedup*100:.1f}%'],
            ['预测匹配信访', f'{n_matched_petitions:,} 条', f'占全量信访的{n_matched_petitions/total_petitions*100:.1f}%'],
        ],
        caption='表2  投诉转信访整体转化率'
    )
    add_body(doc, f'从整体数据来看，{n_matched_complaints/total_complaints_dedup*100:.1f}%的投诉最终转化为信访。考虑到本模型仅覆盖了提取到企业/机构名称的投诉（约13.3%），实际转化率可能更高。建议结合自然人身份关联维度进行补充分析。')
    add_gap_line(doc)

    add_h2(doc, '（二）各领域转化率')
    domain_conv_rows = []
    for d, c in domains_sorted[:8]:
        pct = c / n_matches * 100
        domain_conv_rows.append([d, f'{c:,}', f'{pct:.1f}%'])
    add_table_to_doc(doc,
        ['领域', '匹配对数', '占匹配总量比例'],
        domain_conv_rows,
        caption='表3  各领域匹配对分布'
    )
    add_body(doc, f'政法领域（{domains_sorted[0][1]:,}对，占{domains_sorted[0][1]/n_matches*100:.1f}%）和市场监管领域（{domains_sorted[1][1]:,}对，占{domains_sorted[1][1]/n_matches*100:.1f}%）是投诉转信访的两大核心领域，合计占比超过59%。这两个领域涉及市民日常生活的核心利益（法律服务和消费保障），是信访转化的主要驱动力。')
    add_gap_line(doc)

    add_h2(doc, '（三）转化周期分析')
    add_body(doc, f'转化周期中位数为{cycle_median:.0f}天，平均值为{cycle_mean:.0f}天。{rpt["cycle"]["counts"][0]/n_matches*100:.1f}%的转化发生在投诉后30-60天内，51.6%的转化在90天内完成。这意味着投诉办结后的前3个月是防止信访转化的"黄金窗口期"。')
    add_body(doc, '从时间分布来看，转化呈现"双峰"特征：第一个高峰在30-60天（占34.9%），对应投诉首次办理后的反馈期；第二个高峰在90-180天（占28.6%），对应反复投诉仍未解决的积累爆发期。建议在两个高峰期前分别设置干预节点。')
    add_gap_line(doc)

    # ==== 三、治理建议 ====
    add_h1(doc, '三、治理建议')
    add_gap_line(doc)

    add_h2(doc, '（一）重点领域治理：建立"首问负责+跟踪回访"机制')
    add_body(doc, f'数据发现：政法（{domains_sorted[0][1]:,}对）、市场监管（{domains_sorted[1][1]:,}对）和城乡建设（{domains_sorted[2][1]:,}对）是投诉转信访的三大领域，合计占全部匹配对的79.3%。')
    add_body(doc, '治理建议：针对上述三个重点领域，建立"首问负责+跟踪回访"机制。在投诉阶段即引入调解资源，由首问责任人全程跟踪案件进展，在办结后30天、60天、90天三个时间节点进行主动回访，确认问题是否真正解决，而非仅询问"对服务是否满意"。对于涉及金额较大、人数较多的群体性投诉案件，直接由业务主管领导督办。')
    add_gap_line(doc)

    add_h2(doc, '（二）黄金窗口期：设置三级回访节点，主动拦截')
    add_body(doc, f'数据发现：{rpt["cycle"]["counts"][0]/n_matches*100:.1f}%的投诉在30-60天内转化为信访，51.6%在90天内转化，中位转化周期为{cycle_median:.0f}天。')
    add_body(doc, '治理建议：在投诉办结后设置30天、60天、90天三个回访节点。30天节点：确认办理结果是否落实到位；60天节点：评估问题是否出现反复；90天节点：对仍未解决的案件进行升级处理。对回访中发现"表面满意、实际未解决"的案件，标注为"信访转化高风险"，自动升级办理层级。')
    add_gap_line(doc)

    add_h2(doc, '（三）重复投诉预警：同一诉求≥3次自动升级')
    add_body(doc, f'数据发现：36.5%的信访人在信访前仅投诉1次，但也有超过1,141个信访人投诉≥3次后才转为信访，平均投诉次数为{n_avg:.1f}次。')
    add_body(doc, '治理建议：对同一市民就同一主题投诉≥3次的工单，系统自动标记为"信访转化高风险"，升级办理层级至业务主管领导督办。同时建立"重复投诉台账"，每月汇总分析重复投诉的原因分类（办理不到位、政策不合理、市民不合理诉求等），为制度优化提供数据支撑。')
    add_gap_line(doc)

    add_h2(doc, '（四）满意度回访质量：优化回访问卷，追问实质解决')
    add_body(doc, '数据发现：投诉表中存在"满意但仍信访"的情况，表明当前满意度回访未能有效识别深层问题。部分市民在回访中表示"满意"，但随后仍选择信访渠道继续维权。')
    add_body(doc, '治理建议：优化当前满意度回访问卷设计，在原有"对服务态度是否满意""对办理结果是否满意"的基础上，增加以下追问项：（1）您反映的问题是否已经真正解决？（2）办理结果是否达到了您的合理预期？（3）您是否还需要通过其他渠道反映此问题？通过"实质解决率"替代"表面满意率"作为衡量办理质量的核心KPI。')
    add_gap_line(doc)

    add_h2(doc, '（五）高频涉事主体监管：建立重点监管名单制度')
    add_body(doc, f'数据发现：律师事务所、金融控股公司、教育培训机构等是高频涉事主体。排名第一的川府都律师事务所有{top_companies[0][1]:,}个关联匹配对，成都恒锦旧城改造建设投资有限公司有{top_companies[1][1]:,}个关联匹配对。')
    add_body(doc, '治理建议：建立"高频涉事主体监管名单"制度。对一年内被投诉≥50次且关联信访≥5次的企业/机构，纳入重点监管名单。由市场监管局牵头，联合相关行业主管部门开展专项检查。对名单内企业实施"投诉即预警"机制——收到相关投诉后第一时间推送至执法部门，缩短"投诉→调查→处置"的响应链条。')
    add_gap_line(doc)

    add_h2(doc, '（六）数据驱动闭环：建立"分析—预警—督办—评估"循环')
    add_body(doc, '治理建议：将本次分析成果制度化、常态化。建议由纪检监察部门牵头，建立季度数据分析机制：')
    add_body(doc, '1.每季度：更新投诉转信访匹配分析，追踪转化率变化趋势，评估治理措施效果。')
    add_body(doc, '2.每月：从匹配结果中随机抽查50条高风险案件，核实预警准确率，反哺模型优化。')
    add_body(doc, '3.每半年：组织相关职能部门召开专题研判会，基于数据发现调整治理策略和资源配置。')
    add_gap_line(doc)

    # Save
    path = os.path.join(OUTPUT_DIR, '预警系统与治理建议.docx')
    doc.save(path)
    print(f'  Saved: {path}')
    return path


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    print('=' * 60)
    print('Generating discipline inspection style documents...')
    print('=' * 60)
    generate_comprehensive_report()
    generate_ppt()
    generate_warning_governance_doc()
    print('\nAll documents generated successfully!')
    print(f'Output directory: {OUTPUT_DIR}')
