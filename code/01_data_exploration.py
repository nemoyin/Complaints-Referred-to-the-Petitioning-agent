"""
Step 1: 数据探索与验证
- 读取全量投诉表（2022—2026年12345数据（纪委）.xlsx）和信访表（23年-26年5月8日信访信息.xls）
- 验证字段结构与小样本一致性
- 统计总量、时间跨度
- 检查投诉文本中【涉诉对象】标签覆盖率
- 检查投诉表是否包含自然人标识字段（姓名/手机号/身份证号）
"""

import pandas as pd
import re
import os
from datetime import datetime

# ============================================================
# 配置
# ============================================================
DATA_DIR = r"E:\mysql\专项数据分析\投诉转信访0620"
COMPLAINT_FULL = os.path.join(DATA_DIR, "2022—2026年12345数据（纪委）.xlsx")
PETITION_FULL = os.path.join(DATA_DIR, "23年-26年5月8日信访信息.xls")

OUTPUT_DIR = os.path.join(DATA_DIR, "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 投诉小样本列名（已验证）
COMPLAINT_COLS = ['年份', '工单编号', '来电时间', '来电内容', '回复部门', '回复内容', '态度满意情况', '结果满意情况', '评价内容']

# 信访小样本列名（已验证）
PETITION_COLS_SAMPLE = [
    '信访件编号', '标题', '信访人姓名', '信访人地址', '信访类型', '信访人数', '内容分类',
    '概况信息', '投诉内容', '受信人', '联名人或随访人', '所属单位', '信访目的', '信访事项原因',
    '首次信访机构名称', '首次信访日期', '热点问题', '所属系统', '信访限办日期',
    '被反映人', '被反映人职务等级', '被反映人职务', '被反映人住址', '信访事项备注', '信访形式',
    '本单位初次信访时间', '全国初次信访时间', '去向责任单位', '是否三跨三分离', '是否积案',
    '是否复查', '是否复核', '是否审核认定办结', '是否联名', '是否重大紧急', '是否匿名',
    '是否涉法涉诉', '是否涉港', '是否涉澳', '是否涉台', '是否涉外', '是否涉侨',
    '是否依法逐级走访', '是否本级初访', '是否扬言', '是否公开', '是否督查督办', '是否越级',
    '是否超期', '是否办结', '是否群访', '是否领导包案', '信访人性别', '信访人国籍',
    '信访人民族', '信访人详细地址', '信访人证件类型', '信访人证件号码', '信访人户口所在地址',
    '信访人户口所在详细地址', '信访人通讯地址', '信访人通讯地址详细地址', '工作单位', '邮政编码',
    '固定电话', '邮箱', '生日', '职业', '政治面貌', '常用住址', '常用住址详细地址',
    '办理情况', '是否代理', '采纳情况', '首办代理员归属地', '上级代理员归属地',
    '自查内容', '抽查内容', '核查内容', '交督办件办理质量内容', '信访案件标签', '问题小区'
]


def explore_complaint_full():
    """探索全量投诉表"""
    print("=" * 60)
    print("【1】全量投诉表探索")
    print("=" * 60)

    print(f"\n读取文件: {COMPLAINT_FULL}")
    df = pd.read_excel(COMPLAINT_FULL)
    print(f"  行数: {len(df):,}")
    print(f"  列数: {len(df.columns)}")

    # 列名校验
    print(f"\n--- 列名对比 ---")
    print(f"  小样本列名: {COMPLAINT_COLS}")
    print(f"  全量表列名: {list(df.columns)}")
    matched = all(c in df.columns for c in COMPLAINT_COLS)
    extra = [c for c in df.columns if c not in COMPLAINT_COLS]
    missing = [c for c in COMPLAINT_COLS if c not in df.columns]
    print(f"  结构一致: {matched}")
    if extra:
        print(f"  全量额外列: {extra}")
    if missing:
        print(f"  全量缺失列: {missing}")

    # 时间跨度
    if '来电时间' in df.columns:
        df['来电时间'] = pd.to_datetime(df['来电时间'], errors='coerce')
        print(f"\n--- 时间跨度 ---")
        print(f"  最早投诉: {df['来电时间'].min()}")
        print(f"  最晚投诉: {df['来电时间'].max()}")

    # 年份分布
    if '年份' in df.columns:
        print(f"\n--- 年份分布 ---")
        print(df['年份'].value_counts().sort_index().to_string())

    # 【涉诉对象】标签覆盖率
    if '来电内容' in df.columns:
        print(f"\n--- 【涉诉对象】标签覆盖率 ---")
        total = len(df)
        has_tag = df['来电内容'].dropna().str.contains(r'【涉诉对象】', na=False).sum()
        print(f"  含【涉诉对象】标签: {has_tag}/{total} ({has_tag/total*100:.1f}%)")

    # 检查投诉表中是否有人口属性字段（在来电内容中搜索手机号、身份证号模式）
    if '来电内容' in df.columns:
        print(f"\n--- 自然人标识检查（从来电内容文本中提取） ---")
        sample_texts = df['来电内容'].dropna().head(500).str.cat(sep=' ')
        phone_pattern = r'1[3-9]\d{9}'
        id_pattern = r'\d{6}(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[\dXx]'
        phones_found = len(re.findall(phone_pattern, sample_texts))
        ids_found = len(re.findall(id_pattern, sample_texts))
        print(f"  前500条文本中检测到手机号: {phones_found} 次")
        print(f"  前500条文本中检测到身份证号: {ids_found} 次")

    # 满意度字段值分布
    for col in ['态度满意情况', '结果满意情况', '办理意见']:
        if col in df.columns:
            print(f"\n--- [{col}] 值分布 ---")
            print(df[col].value_counts().to_string())

    # 回复部门分布
    if '回复部门' in df.columns:
        print(f"\n--- 回复部门 TOP-10 ---")
        print(df['回复部门'].value_counts().head(10).to_string())

    return df


def explore_petition_full():
    """探索全量信访表"""
    print("\n" + "=" * 60)
    print("【2】全量信访表探索")
    print("=" * 60)

    print(f"\n读取文件: {PETITION_FULL}")
    df = pd.read_excel(PETITION_FULL)
    print(f"  行数: {len(df):,}")
    print(f"  列数: {len(df.columns)}")

    # 列名校验
    print(f"\n--- 列名对比 ---")
    print(f"  小样本列数: {len(PETITION_COLS_SAMPLE)}")
    print(f"  全量列数: {len(df.columns)}")
    matched_cols = [c for c in PETITION_COLS_SAMPLE if c in df.columns]
    extra = [c for c in df.columns if c not in PETITION_COLS_SAMPLE]
    missing = [c for c in PETITION_COLS_SAMPLE if c not in df.columns]
    print(f"  匹配列数: {len(matched_cols)}/{len(PETITION_COLS_SAMPLE)}")
    if extra:
        print(f"  全量额外列 ({len(extra)}): {extra}")
    if missing:
        print(f"  小样本有但全量缺失 ({len(missing)}): {missing}")

    # 时间跨度
    for time_col in ['信访限办日期', '本单位初次信访时间']:
        if time_col in df.columns:
            df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
    # 信访日期也可能在办理情况中
    print(f"\n--- 信访限办日期 时间跨度 ---")
    if '信访限办日期' in df.columns:
        print(f"  最早: {df['信访限办日期'].min()}")
        print(f"  最晚: {df['信访限办日期'].max()}")

    # 信访类型分布
    if '信访类型' in df.columns:
        print(f"\n--- 信访类型分布 ---")
        print(df['信访类型'].value_counts().to_string())

    # 内容分类分布
    if '内容分类' in df.columns:
        print(f"\n--- 内容分类 TOP-15 ---")
        print(df['内容分类'].value_counts().head(15).to_string())

    # 信访目的
    if '信访目的' in df.columns:
        print(f"\n--- 信访目的分布 ---")
        print(df['信访目的'].value_counts().to_string())

    # 所属系统
    if '所属系统' in df.columns:
        print(f"\n--- 所属系统分布 ---")
        print(df['所属系统'].value_counts().to_string())

    # 性别/年龄
    if '信访人性别' in df.columns:
        print(f"\n--- 信访人性别分布 ---")
        print(df['信访人性别'].value_counts().to_string())

    if '生日' in df.columns:
        print(f"\n--- 生日有效值 ---")
        birthdays = pd.to_datetime(df['生日'], errors='coerce')
        valid = birthdays.notna().sum()
        print(f"  有效生日: {valid}/{len(df)} ({valid/len(df)*100:.1f}%)")
        if valid > 0:
            now = datetime.now()
            ages = birthdays.dropna().apply(lambda x: now.year - x.year - ((now.month, now.day) < (x.month, x.day)))
            print(f"  年龄范围: {int(ages.min())} ~ {int(ages.max())}")
            print(f"  中位年龄: {int(ages.median())}")

    # 去向责任单位
    if '去向责任单位' in df.columns:
        print(f"\n--- 去向责任单位 (去重数) ---")
        units = df['去向责任单位'].dropna()
        all_units = set()
        for u in units:
            for part in str(u).split('|'):
                part = part.strip()
                if part:
                    all_units.add(part)
        print(f"  唯一下级单位数: {len(all_units)}")

    # 投诉内容字段覆盖率
    if '投诉内容' in df.columns:
        print(f"\n--- 投诉内容字段覆盖率 ---")
        complaint_filled = df['投诉内容'].notna().sum()
        print(f"  非空: {complaint_filled}/{len(df)} ({complaint_filled/len(df)*100:.1f}%)")
    if '概况信息' in df.columns:
        print(f"\n--- 概况信息字段覆盖率 ---")
        summary_filled = df['概况信息'].notna().sum()
        print(f"  非空: {summary_filled}/{len(df)} ({summary_filled/len(df)*100:.1f}%)")

    # 是否办结
    if '是否办结' in df.columns:
        print(f"\n--- 是否办结分布 ---")
        print(df['是否办结'].value_counts().to_string())

    return df


def save_exploration_summary(df_complaint, df_petition):
    """保存探索摘要"""
    summary_path = os.path.join(OUTPUT_DIR, "01_exploration_summary.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"数据探索摘要 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"[投诉表] {COMPLAINT_FULL}\n")
        f.write(f"  行数: {len(df_complaint):,}\n")
        f.write(f"  列数: {len(df_complaint.columns)}\n")
        f.write(f"  列名: {list(df_complaint.columns)}\n\n")

        f.write(f"[信访表] {PETITION_FULL}\n")
        f.write(f"  行数: {len(df_petition):,}\n")
        f.write(f"  列数: {len(df_petition.columns)}\n")
        f.write(f"  列名: {list(df_petition.columns)}\n")

    print(f"\n探索摘要已保存至: {summary_path}")


def main():
    print("=" * 60)
    print("投诉转信访分析 - Step 1: 数据探索与验证")
    print(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    df_complaint = explore_complaint_full()
    df_petition = explore_petition_full()
    save_exploration_summary(df_complaint, df_petition)

    print("\n" + "=" * 60)
    print("Step 1 完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
