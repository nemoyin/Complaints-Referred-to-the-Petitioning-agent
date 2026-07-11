"""
Step 2: 实体提取模块（修订版）
- 投诉表有5个Sheet（2022-2026），列名有两套口径需统一
- 从投诉文本和信访文本中提取被投诉主体（企业全称）
- 提取地址信息作为辅助锚点
- 全量投诉表无【涉诉对象】标签，用开放域正则提取
"""

import pandas as pd
import re
import os
import json
import time
from collections import defaultdict

# ============================================================
# 配置
# ============================================================
DATA_DIR = r"E:\mysql\专项数据分析\投诉转信访0620"
COMPLAINT_FULL = os.path.join(DATA_DIR, "2022—2026年12345数据（纪委）.xlsx")
PETITION_FULL = os.path.join(DATA_DIR, "23年-26年5月8日信访信息.xls")
OUTPUT_DIR = os.path.join(DATA_DIR, "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 统一列名（标准化到2025-2026口径）
UNIFIED_COLS = ['年份', '工单编号', '来电时间', '来电内容', '回复部门', '回复内容', '态度满意情况', '结果满意情况', '评价内容']

# 2022-2024 → 统一列名映射
COL_MAP_OLD = {
    '年份': '年份',
    '工单编号': '工单编号',
    '来电时间': '来电时间',
    '来电内容': '来电内容',
    '办理单位': '回复部门',
    '办理结果': '回复内容',
    '态度是否满意': '态度满意情况',
    '评价是否满意': '结果满意情况',
    '评价详情': '评价内容',
}

# 2025-2026 → 统一列名（基本一致，仅做校验）
COL_MAP_NEW = {
    '年份': '年份',
    '工单编号': '工单编号',
    '来电时间': '来电时间',
    '来电内容': '来电内容',
    '回复部门': '回复部门',
    '回复内容': '回复内容',
    '态度满意情况': '态度满意情况',
    '结果满意情况': '结果满意情况',
    '评价内容': '评价内容',
}


def normalize_complaint_df(df, year_label):
    """标准化投诉DataFrame列名到统一口径"""
    cols = list(df.columns)

    # 判断是哪套口径
    if '办理单位' in cols:
        col_map = COL_MAP_OLD
    elif '回复部门' in cols:
        col_map = COL_MAP_NEW
    else:
        # 尝试匹配
        print(f"  WARNING: Unknown columns for {year_label}: {cols}")
        return df

    df_renamed = df.rename(columns=col_map)
    # 只保留统一列
    unified = df_renamed[[c for c in UNIFIED_COLS if c in df_renamed.columns]]
    return unified


# ============================================================
# 企业名提取模式（已修复非贪婪+长度限制）
# ============================================================
COMPANY_PATTERNS = [
    # 企业（5类标准后缀）
    r'[一-鿿（）()\d]{2,30}?(?:集团有限公司|集团股份有限公司|股份有限公司|有限责任公司|有限公司)',
    r'[一-鿿（）()\d]{2,30}?(?:合伙企业|普通合伙企业|有限合伙企业|特殊普通合伙)',
    r'[一-鿿（）()\d]{2,30}?(?:个人独资企业|外资企业|全民所有制|集体所有制|联营企业|股份合作企业)',
    r'[一-鿿（）()\d]{2,20}?律师事务所',
    r'[一-鿿（）()\d]{2,30}?农民专业(?:合作)?社(?:联合社)?',
    # 政府机构（含全称局/办，是有效投诉对象）
    r'[一-鿿（）()]{2,20}?(?:市场监督管理局|规划和自然资源局|住房建设和交通运输局|'
    r'人力资源和社会保障局|卫生健康局|教育局|文体旅局|公安局|城管局|税务局|信访局|司法局|'
    r'市场监管局|人社局|住建局|卫健局|文体局)',
    r'[一-鿿（）()]{2,20}?(?:街道办事处|镇人民政府|乡人民政府)',
    # 事业单位（常见投诉对象）
    r'[一-鿿（）()\d]{2,20}?(?:医院|社区卫生服务中心|学校|幼儿园)',
]

ADDRESS_PATTERNS = [
    r'(?:[一-鿿]+(?:路|街|大道|巷))[\d]+号(?:[\d]+栋|[\d]+幢)?(?:[\d]+单元)?(?:[\d]+层)?(?:[\d]+号)?',
    r'[一-鿿]+区[一-鿿]+(?:镇|街道)[一-鿿]+(?:村|社区)[\d]+组',
    r'(?:四川省|成都市)?[一-鿿]+(?:区|县)[一-鿿]+(?:路|街|大道)[\d]+号',
    r'(?:四川省)?(?:成都市)?[一-鿿]+区[一-鿿]+(?:路|街|大道)?[\d]+号(?:[\d]+号楼|[\d]+栋)?(?:[\d]+层)?',
]

# 仅过滤确非投诉主体的通信渠道和纯行政区名
NON_ENTITY_FILTER = re.compile(
    r'12345|市长热线|区长热线|'
    r'^成都市$|^四川省$'
)

# 保留旧名兼容（已弃用，指向新名）
NON_COMPANY_FILTER = NON_ENTITY_FILTER

COMPANY_RE = re.compile('|'.join(COMPANY_PATTERNS))
ADDRESS_RE = re.compile('|'.join(ADDRESS_PATTERNS))


def clean_company_name(name):
    """清洗企业名，去除前面多余的动词/介词/标点等噪声"""
    noise_patterns = [
        r'^[现当]对', r'^[现当]就', r'^投诉', r'^举报', r'^反映',
        r'^[涉关]于', r'^[请转交]', r'^建议', r'^要求', r'^希望',
        r'^[被为]', r'^由', r'^[在从向对跟和与]',
        r'^[一二三四五六七八九十\d]+[、，。,\.\s]*',
        r'^[的之]', r'^[：:]\s*', r'^[,，。！？；：\s]+',
    ]
    cleaned = name
    for pattern in noise_patterns:
        cleaned = re.sub(pattern, '', cleaned)
    cleaned = re.sub(r'^[，,。！？；：\s]+', '', cleaned)
    return cleaned


def extract_companies(text):
    """从文本中提取所有企业全称"""
    if pd.isna(text) or not isinstance(text, str):
        return []
    matches = COMPANY_RE.findall(text)
    seen = set()
    result = []
    for m in matches:
        m = clean_company_name(m)
        if len(m) < 6:
            continue
        if NON_ENTITY_FILTER.search(m):
            continue
        if m not in seen:
            seen.add(m)
            result.append(m)
    return result


def extract_addresses(text):
    """从文本中提取地址信息"""
    if pd.isna(text) or not isinstance(text, str):
        return []
    matches = ADDRESS_RE.findall(text)
    seen = set()
    result = []
    for m in matches:
        if len(m) >= 8 and m not in seen:
            seen.add(m)
            result.append(m)
    return result


def extract_complaint_entities(text):
    """从投诉文本中提取实体（企业名/地址/诉求）"""
    if pd.isna(text) or not isinstance(text, str):
        return {'companies': [], 'addresses': [], 'demand': ''}

    result = {'companies': [], 'addresses': [], 'demand': ''}

    # 尝试提取结构标签（少数文本有）
    obj_match = re.search(r'【涉诉对象】\s*(.+?)(?:【|$)', text)
    if obj_match:
        result['companies'] = extract_companies(obj_match.group(1))
    else:
        result['companies'] = extract_companies(text)

    addr_match = re.search(r'【商家地址】\s*(.+?)(?:【|$)', text)
    if addr_match:
        result['addresses'] = extract_addresses(addr_match.group(1))
    else:
        result['addresses'] = extract_addresses(text)

    demand_match = re.search(r'【投诉诉求】\s*(.+?)(?:【|$)', text)
    if not demand_match:
        demand_match = re.search(r'(?:诉求|要求)[：:]\s*(.+?)(?:\r|\n|$)', text)
    if demand_match:
        result['demand'] = demand_match.group(1).strip()[:500]

    return result


def extract_petition_entities(row):
    """从信访记录中提取被投诉主体"""
    companies = []
    for field in ['标题', '概况信息', '投诉内容']:
        text = str(row.get(field, ''))
        if text and text != 'nan':
            companies.extend(extract_companies(text))

    # 地址
    addresses = []
    detail_addr = row.get('信访人详细地址', '')
    if pd.notna(detail_addr) and str(detail_addr).strip():
        addresses.append(str(detail_addr).strip())
    for field in ['投诉内容', '概况信息', '标题']:
        text = str(row.get(field, ''))
        if text and text != 'nan':
            addresses.extend(extract_addresses(text))

    # 去重
    seen_c = set()
    companies_uniq = []
    for c in companies:
        if c not in seen_c:
            seen_c.add(c)
            companies_uniq.append(c)

    return {
        'companies': companies_uniq,
        'addresses': list(set(addresses)),
    }


def process_all_complaints():
    """处理全量投诉数据（多Sheet），先排重再提取实体"""
    print("\n--- 处理投诉数据（多Sheet） ---")
    xl = pd.ExcelFile(COMPLAINT_FULL)

    all_entities = []
    total_rows = 0
    total_deduped = 0
    complaint_summary = []

    for sheet in xl.sheet_names:
        t0 = time.time()
        df = pd.read_excel(xl, sheet_name=sheet)
        df = normalize_complaint_df(df, sheet)

        # ===== 排重：按工单编号去重，保留首条 =====
        before = len(df)
        df = df.drop_duplicates(subset=['工单编号'], keep='first')
        after = len(df)
        dup_removed = before - after
        total_deduped += dup_removed
        if dup_removed > 0:
            print(f"  [{sheet}] 排重: {before:,} → {after:,} (去除{dup_removed:,}条重复)")
        # ===========================================

        # 确保来电时间可解析
        if '来电时间' in df.columns:
            df['来电时间'] = pd.to_datetime(df['来电时间'], errors='coerce')

        n = len(df)
        total_rows += n
        entities_sheet = []

        for idx, row in df.iterrows():
            if idx % 50000 == 0:
                print(f"  [{sheet}] 进度: {idx}/{n}")

            ents = extract_complaint_entities(row.get('来电内容', ''))
            entities_sheet.append({
                'sheet': sheet,
                'complaint_idx': idx,
                '工单编号': str(row.get('工单编号', '')),
                '来电时间': str(row.get('来电时间', '')),
                '来电内容': str(row.get('来电内容', ''))[:500],
                'companies': ents['companies'],
                'addresses': ents['addresses'],
                'demand': ents['demand'],
                '回复部门': str(row.get('回复部门', '')),
                '态度满意情况': str(row.get('态度满意情况', '')),
                '结果满意情况': str(row.get('结果满意情况', '')),
            })

        all_entities.extend(entities_sheet)

        # 统计
        has_company = sum(1 for e in entities_sheet if e['companies'])
        has_address = sum(1 for e in entities_sheet if e['addresses'])
        elapsed = time.time() - t0
        complaint_summary.append({
            'sheet': sheet,
            'rows': n,
            'has_company': has_company,
            'has_address': has_address,
            'pct_company': has_company / n * 100,
            'pct_address': has_address / n * 100,
        })
        print(f"  [{sheet}] 完成: {n:,}行, 有企业名:{has_company:,}({has_company/n*100:.1f}%), 有地址:{has_address:,}({has_address/n*100:.1f}%), 耗时:{elapsed:.0f}s")

    print(f"\n  投诉总计: {total_rows:,} 行(排重前), {total_rows - total_deduped:,} 行(排重后), 去除重复: {total_deduped:,}")
    print(f"  实体记录: {len(all_entities):,}")

    # 打印汇总
    print(f"\n  Sheet汇总:")
    for s in complaint_summary:
        print(f"    {s['sheet']}: {s['rows']:,}行, 企业名:{s['has_company']:,}({s['pct_company']:.1f}%), 地址:{s['has_address']:,}({s['pct_address']:.1f}%)")

    return all_entities


def process_all_petitions():
    """处理全量信访数据，先排重再提取实体"""
    print("\n--- 处理信访数据 ---")
    df = pd.read_excel(PETITION_FULL)

    # ===== 排重：按信访件编号去重，保留首条 =====
    before = len(df)
    df = df.drop_duplicates(subset=['信访件编号'], keep='first')
    after = len(df)
    dup_removed = before - after
    if dup_removed > 0:
        print(f"  排重: {before:,} → {after:,} (去除{dup_removed:,}条重复)")
    # ===========================================

    entities = []
    for idx, row in df.iterrows():
        if idx % 5000 == 0:
            print(f"  进度: {idx}/{len(df)}")

        ents = extract_petition_entities(row)
        entities.append({
            'petition_idx': idx,
            '信访件编号': str(row.get('信访件编号', '')),
            '信访人姓名': str(row.get('信访人姓名', '')),
            '信访人性别': str(row.get('信访人性别', '')),
            '生日': str(row.get('生日', '')),
            'companies': ents['companies'],
            'addresses': ents['addresses'],
            '标题': str(row.get('标题', ''))[:300],
            '概况信息': str(row.get('概况信息', ''))[:300],
            '投诉内容': str(row.get('投诉内容', ''))[:500] if pd.notna(row.get('投诉内容')) else '',
            '内容分类': str(row.get('内容分类', '')),
            '信访日期': str(row.get('信访限办日期', '')),
            '信访类型': str(row.get('信访类型', '')),
            '信访目的': str(row.get('信访目的', '')),
            '所属系统': str(row.get('所属系统', '')),
            '去向责任单位': str(row.get('去向责任单位', '')),
            '是否办结': str(row.get('是否办结', '')),
        })

    n = len(entities)
    has_company = sum(1 for e in entities if e['companies'])
    has_address = sum(1 for e in entities if e['addresses'])
    print(f"  信访总量: {n:,}")
    print(f"  有企业名: {has_company:,} ({has_company/n*100:.1f}%)")
    print(f"  有地址: {has_address:,} ({has_address/n*100:.1f}%)")

    return entities


def analyze_intersection(complaint_entities, petition_entities):
    """分析两表企业交集"""
    print("\n--- 企业交集分析 ---")

    comp_freq = defaultdict(int)
    for e in complaint_entities:
        for c in e['companies']:
            comp_freq[c] += 1

    pet_freq = defaultdict(int)
    for e in petition_entities:
        for c in e['companies']:
            pet_freq[c] += 1

    comp_set = set(comp_freq.keys())
    pet_set = set(pet_freq.keys())
    intersection = comp_set & pet_set

    print(f"  投诉表唯一企业: {len(comp_set):,}")
    print(f"  信访表唯一企业: {len(pet_set):,}")
    print(f"  两表交集企业: {len(intersection):,}")

    # 交集TOP
    inter_freq = {c: (comp_freq[c], pet_freq[c]) for c in intersection}
    print(f"\n  交集TOP-20:")
    for company, (fc, fp) in sorted(inter_freq.items(), key=lambda x: x[1][0] + x[1][1], reverse=True)[:20]:
        print(f"    {company}: 投诉{fc}次, 信访{fp}次")

    return comp_freq, pet_freq


def save_entities(complaint_entities, petition_entities):
    """保存实体提取结果"""
    # 信访全量保存
    pet_path = os.path.join(OUTPUT_DIR, '02_petition_entities.json')
    with open(pet_path, 'w', encoding='utf-8') as f:
        json.dump(petition_entities, f, ensure_ascii=False, indent=2)
    print(f"\n信访实体({len(petition_entities)}条) → {pet_path}")

    # 投诉：只保存有企业名的记录（压缩存储）
    comp_with_company = [e for e in complaint_entities if e['companies']]
    comp_path = os.path.join(OUTPUT_DIR, '02_complaint_entities_with_company.json')
    with open(comp_path, 'w', encoding='utf-8') as f:
        json.dump(comp_with_company, f, ensure_ascii=False, indent=2)
    print(f"投诉实体(有企业名, {len(comp_with_company)}条) → {comp_path}")


def main():
    t_start = time.time()
    print("=" * 60)
    print("投诉转信访分析 - Step 2: 实体提取模块（修订版·多Sheet）")
    print("=" * 60)

    complaint_entities = process_all_complaints()
    petition_entities = process_all_petitions()
    analyze_intersection(complaint_entities, petition_entities)
    save_entities(complaint_entities, petition_entities)

    print(f"\nStep 2 完成！总耗时: {time.time() - t_start:.0f}秒")


if __name__ == "__main__":
    main()
