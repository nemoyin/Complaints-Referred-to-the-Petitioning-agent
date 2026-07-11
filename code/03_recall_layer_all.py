"""
Step 3: 召回层实现
- 基于实体提取结果，用精确匹配+模糊匹配+时间窗过滤生成候选匹配对
- 目标：高召回（≥95%真匹配对在候选集中），大幅压缩候选空间
"""

import pandas as pd
import re
import os
import json
import time
from collections import defaultdict
from rapidfuzz import fuzz, process

# ============================================================
# 配置
# ============================================================
DATA_DIR = r"E:\mysql\专项数据分析\投诉转信访0620"
OUTPUT_DIR = os.path.join(DATA_DIR, "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 时间窗配置（天）- 放宽到双向，支持先访后诉和既诉又访
TIME_WINDOW_MIN = -360  # 允许信访在前，最多360天
TIME_WINDOW_MAX = 360   # 投诉在前，最多360天


def load_entities():
    """加载Step 2输出的实体提取结果"""
    print("加载实体数据...")

    # 投诉实体（只加载有企业名的）
    comp_path = os.path.join(OUTPUT_DIR, '02_complaint_entities_with_company.json')
    with open(comp_path, 'r', encoding='utf-8') as f:
        complaint_entities = json.load(f)
    print(f"  投诉实体(有企业名): {len(complaint_entities):,} 条")

    # 信访实体（全量）
    pet_path = os.path.join(OUTPUT_DIR, '02_petition_entities.json')
    with open(pet_path, 'r', encoding='utf-8') as f:
        petition_entities = json.load(f)
    print(f"  信访实体: {len(petition_entities):,} 条")

    return complaint_entities, petition_entities


def normalize_company(name):
    """标准化企业名用于匹配（去除地名括号、空格等）"""
    name = name.strip()
    name = re.sub(r'[（(].+?[）)]', '', name)  # 去除括号内容（通常是地名）
    name = re.sub(r'\s+', '', name)
    return name


def exact_company_match(comp_entities, pet_entities):
    """
    精确企业名匹配
    投诉中的企业名 == 信访中的企业名（标准化后）
    """
    print("\n[1/3] 精确企业名匹配...")
    pairs = []

    # 构建信访企业名到信访记录的索引
    pet_by_company = defaultdict(list)
    for pe in pet_entities:
        for company in pe['companies']:
            key = normalize_company(company)
            pet_by_company[key].append(pe)

    for ce in comp_entities:
        for company in ce['companies']:
            key = normalize_company(company)
            if key in pet_by_company:
                for pe in pet_by_company[key]:
                    pairs.append({
                        'complaint': ce,
                        'petition': pe,
                        'match_type': 'exact_company',
                        'company_match': company,
                        'entity_score': 1.0,
                    })

    # 去重（同一对投诉-信访可能通过多个企业名匹配）
    seen = set()
    unique_pairs = []
    for p in pairs:
        pair_key = (p['complaint']['工单编号'], p['petition']['信访件编号'])
        if pair_key not in seen:
            seen.add(pair_key)
            unique_pairs.append(p)

    print(f"  精确匹配候选对: {len(unique_pairs)}")
    return unique_pairs


def fuzzy_company_match(comp_entities, pet_entities, threshold=75):
    """
    模糊企业名匹配
    使用Token Sort Ratio处理简称/笔误/顺序差异
    """
    print(f"\n[2/3] 模糊企业名匹配 (threshold={threshold})...")

    # 收集所有唯一的企业名
    comp_companies = set()
    for ce in comp_entities:
        for c in ce['companies']:
            comp_companies.add(normalize_company(c))

    pet_companies = set()
    for pe in pet_entities:
        for c in pe['companies']:
            pet_companies.add(normalize_company(c))

    print(f"  投诉唯一企业: {len(comp_companies):,}")
    print(f"  信访唯一企业: {len(pet_companies):,}")

    # 对于信访中的每个企业名，在投诉企业名中找模糊匹配
    fuzzy_matches = {}
    pet_list = list(pet_companies)
    for i, pc in enumerate(pet_list):
        if i % 100 == 0:
            print(f"  模糊匹配进度: {i}/{len(pet_list)}")

        # 使用rapidfuzz找到最佳匹配
        # Token Sort Ratio 对词序不敏感，适合中文企业名
        matches = []
        for cc in comp_companies:
            score = fuzz.token_sort_ratio(pc, cc)
            if score >= threshold:
                matches.append((cc, score))

        if matches:
            # 取最高分
            best = max(matches, key=lambda x: x[1])
            fuzzy_matches[pc] = best

    print(f"  模糊匹配企业对数: {len(fuzzy_matches)}")

    # 生成候选对
    pet_by_company = defaultdict(list)
    for pe in pet_entities:
        for c in pe['companies']:
            key = normalize_company(c)
            if key in fuzzy_matches:
                pet_by_company[key].append(pe)

    comp_by_company = defaultdict(list)
    for ce in comp_entities:
        for c in ce['companies']:
            key = normalize_company(c)
            comp_by_company[key].append(ce)

    pairs = []
    seen_exact = set()  # 记录精确匹配中已有的对
    for pc, (cc, score) in fuzzy_matches.items():
        for pe in pet_by_company.get(pc, []):
            for ce in comp_by_company.get(cc, []):
                pair_key = (ce['工单编号'], pe['信访件编号'])
                if pair_key not in seen_exact:
                    pairs.append({
                        'complaint': ce,
                        'petition': pe,
                        'match_type': 'fuzzy_company',
                        'company_match': f'{cc} ↔ {pc}',
                        'entity_score': score / 100.0,
                    })

    print(f"  模糊匹配候选对: {len(pairs)}")
    return pairs


def address_based_match(comp_entities, pet_entities, threshold=70):
    """
    地址辅助匹配（当企业名匹配不到时）
    """
    print(f"\n[3/3] 地址辅助匹配 (threshold={threshold})...")

    # 构建投诉地址索引
    comp_by_addr = defaultdict(list)
    for ce in comp_entities:
        for addr in ce['addresses']:
            comp_by_addr[addr].append(ce)

    pet_by_addr = defaultdict(list)
    for pe in pet_entities:
        for addr in pe['addresses']:
            pet_by_addr[addr].append(pe)

    # 精确地址匹配
    pairs = []
    seen = set()
    for addr, ce_list in comp_by_addr.items():
        if addr in pet_by_addr:
            for ce in ce_list:
                for pe in pet_by_addr[addr]:
                    pair_key = (ce['工单编号'], pe['信访件编号'])
                    if pair_key not in seen:
                        seen.add(pair_key)
                        pairs.append({
                            'complaint': ce,
                            'petition': pe,
                            'match_type': 'address_exact',
                            'address_match': addr,
                            'entity_score': 0.8,  # 地址匹配置信度略低于企业名
                        })

    print(f"  精确地址匹配: {len(pairs)} 对")

    # 模糊地址匹配（对地址较少的做）
    pet_addrs = list(pet_by_addr.keys())
    comp_addrs = list(comp_by_addr.keys())

    fuzzy_addr_matches = {}
    for pa in pet_addrs[:500]:  # 限制数量避免O(n²)
        best_score = 0
        best_match = None
        for ca in comp_addrs:
            score = fuzz.token_sort_ratio(pa, ca)
            if score > best_score and score >= threshold:
                best_score = score
                best_match = ca
        if best_match:
            fuzzy_addr_matches[pa] = (best_match, best_score)

    # 生成地址模糊匹配对
    addr_fuzzy_pairs = 0
    for pa, (ca, score) in fuzzy_addr_matches.items():
        for pe in pet_by_addr.get(pa, []):
            for ce in comp_by_addr.get(ca, []):
                pair_key = (ce['工单编号'], pe['信访件编号'])
                if pair_key not in seen:
                    seen.add(pair_key)
                    pairs.append({
                        'complaint': ce,
                        'petition': pe,
                        'match_type': 'address_fuzzy',
                        'address_match': f'{ca} ↔ {pa}',
                        'entity_score': score / 100.0 * 0.8,
                    })
                    addr_fuzzy_pairs += 1

    print(f"  模糊地址匹配: {addr_fuzzy_pairs} 对")
    print(f"  地址匹配总计: {len(pairs)} 对")
    return pairs


def apply_time_filter(pairs):
    """应用时间窗过滤：投诉与信访时间差在-360~360天范围内"""
    print("\n--- 时间窗过滤 ---")
    filtered = []
    out_of_window = 0
    no_time = 0

    for p in pairs:
        comp_time_str = p['complaint'].get('来电时间', '')
        pet_time_str = p['petition'].get('信访日期', '')

        try:
            comp_time = pd.to_datetime(comp_time_str)
            pet_time = pd.to_datetime(pet_time_str)
        except:
            no_time += 1
            continue

        if pd.isna(comp_time) or pd.isna(pet_time):
            no_time += 1
            continue

        days_diff = (pet_time - comp_time).days

        # 投诉必须在信访之前，且在时间窗内
        if TIME_WINDOW_MIN <= days_diff <= TIME_WINDOW_MAX:
            p['days_diff'] = days_diff
            filtered.append(p)
        else:
            out_of_window += 1

    print(f"  通过时间窗: {len(filtered)} 对")
    print(f"  超出时间窗: {out_of_window} 对")
    print(f"  时间解析失败: {no_time} 对")

    return filtered


def merge_and_deduplicate(all_pairs):
    """合并多路召回结果并去重"""
    print("\n--- 合并去重 ---")
    seen = {}
    for p in all_pairs:
        key = (p['complaint']['工单编号'], p['petition']['信访件编号'])
        if key not in seen:
            seen[key] = p
        else:
            # 保留分数更高的匹配类型
            if p['entity_score'] > seen[key]['entity_score']:
                seen[key] = p

    result = list(seen.values())
    # 按实体分数降序
    result.sort(key=lambda x: x['entity_score'], reverse=True)
    return result


def generate_candidate_pairs_csv(candidate_pairs):
    """生成候选对CSV供标注使用"""
    print("\n--- 生成候选对CSV ---")

    rows = []
    for i, p in enumerate(candidate_pairs):
        rows.append({
            'pair_id': i,
            'match_type': p['match_type'],
            'entity_score': round(p['entity_score'], 4),
            'days_diff': p.get('days_diff', ''),
            'complaint_id': p['complaint']['工单编号'],
            'complaint_time': p['complaint'].get('来电时间', ''),
            'complaint_text': p['complaint'].get('来电内容', '')[:300],
            'complaint_dept': p['complaint'].get('回复部门', ''),
            'complaint_satisfaction_attitude': p['complaint'].get('态度满意情况', ''),
            'complaint_satisfaction_result': p['complaint'].get('结果满意情况', ''),
            'petition_id': p['petition']['信访件编号'],
            'petition_name': p['petition'].get('信访人姓名', ''),
            'petition_time': p['petition'].get('信访日期', ''),
            'petition_title': p['petition'].get('标题', '')[:200],
            'petition_summary': p['petition'].get('概况信息', '')[:200],
            'petition_content': p['petition'].get('投诉内容', '')[:300],
            'petition_category': p['petition'].get('内容分类', ''),
            'petition_system': p['petition'].get('所属系统', ''),
            'petition_purpose': p['petition'].get('信访目的', ''),
            'company_match': p.get('company_match', ''),
            'address_match': p.get('address_match', ''),
            'label': '',  # 待标注
            'remark': '',  # 备注
        })

    df = pd.DataFrame(rows)

    # 按实体分数降序
    df = df.sort_values('entity_score', ascending=False)

    csv_path = os.path.join(OUTPUT_DIR, '03_candidate_pairs_all.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"  候选对CSV: {csv_path}")
    print(f"  共 {len(df):,} 对")

    # 统计
    print(f"\n  匹配类型分布:")
    for t in df['match_type'].value_counts().index:
        count = df['match_type'].value_counts()[t]
        print(f"    {t}: {count:,} ({count/len(df)*100:.1f}%)")

    print(f"\n  实体分数分布:")
    for bucket in [(0.9, 1.0), (0.8, 0.9), (0.7, 0.8), (0.0, 0.7)]:
        count = len(df[(df['entity_score'] >= bucket[0]) & (df['entity_score'] < bucket[1])])
        print(f"    [{bucket[0]:.1f}, {bucket[1]:.1f}): {count:,} ({count/len(df)*100:.1f}%)")

    # 唯一统计
    unique_complaints = df['complaint_id'].nunique()
    unique_petitions = df['petition_id'].nunique()
    print(f"\n  唯一投诉: {unique_complaints:,}")
    print(f"  唯一信访: {unique_petitions:,}")
    print(f"  平均每信访候选数: {len(df)/unique_petitions:.1f}")

    return df


def main():
    t0 = time.time()
    print("=" * 60)
    print("投诉转信访分析 - Step 3: 召回层")
    print("=" * 60)

    complaint_entities, petition_entities = load_entities()

    # 三路召回
    exact_pairs = exact_company_match(complaint_entities, petition_entities)
    fuzzy_pairs = fuzzy_company_match(complaint_entities, petition_entities, threshold=75)

    # 合并精确+模糊，再去重后做地址匹配（避免重复）
    seen_pairs = set()
    for p in exact_pairs:
        seen_pairs.add((p['complaint']['工单编号'], p['petition']['信访件编号']))
    for p in fuzzy_pairs:
        seen_pairs.add((p['complaint']['工单编号'], p['petition']['信访件编号']))

    addr_pairs_raw = address_based_match(complaint_entities, petition_entities, threshold=70)
    # 只有不在seen中的地址匹配才加入
    addr_pairs = [p for p in addr_pairs_raw
                  if (p['complaint']['工单编号'], p['petition']['信访件编号']) not in seen_pairs]

    # 合并所有召回
    all_pairs = exact_pairs + fuzzy_pairs + addr_pairs
    print(f"\n召回总数(去重前): {len(all_pairs)}")

    # 去重
    all_pairs = merge_and_deduplicate(all_pairs)
    print(f"召回总数(去重后): {len(all_pairs)}")

    # 时间窗过滤
    filtered_pairs = apply_time_filter(all_pairs)

    # 生成候选对CSV
    df = generate_candidate_pairs_csv(filtered_pairs)

    elapsed = time.time() - t0
    print(f"\nStep 3 完成！耗时: {elapsed:.0f}秒")


if __name__ == "__main__":
    main()
