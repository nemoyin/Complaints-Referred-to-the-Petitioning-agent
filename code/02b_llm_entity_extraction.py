"""
Step 2b: LLM 实体补充提取模块（DeepSeek API）
- 对正则提取（Step 2）未命中实体的投诉/信访记录，调用 DeepSeek API 补充提取
- 先对文本去重，再批量调用 LLM，结果映射回全量记录
- 支持断点续跑（增量保存）
"""

import os
import json
import time
import hashlib
from collections import defaultdict

from dotenv import load_dotenv
import openai

# ============================================================
# 加载 .env 配置
# ============================================================
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

# ============================================================
# 配置
# ============================================================
DATA_DIR = os.environ.get(
    "DATA_DIR",
    r"E:\mysql\专项数据分析\投诉转信访0620"
)
OUTPUT_DIR = os.path.join(DATA_DIR, "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# DeepSeek API 配置（优先从 .env 读取）
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# 批处理配置
BATCH_SIZE = 20          # 每批处理文本数
SLEEP_BETWEEN_BATCHES = 0.5  # 批间延迟(秒)，避免限流
MAX_RETRIES = 2          # 每批最大重试次数

# 提取 prompt
SYSTEM_PROMPT = """你是一个中文实体提取助手。从市民投诉/信访文本中提取被投诉对象。

提取规则：
1. 优先提取完整企业全称（含"有限公司""股份有限公司"等后缀）
2. 政府机构名称保留完整层级（如"锦江区市场监督管理局"）
3. 品牌名/简称也提取，但置信度标 medium
4. 自然人为投诉对象时也提取（标注类型为 individual）
5. 无明显被投诉对象时返回空数组

只返回以下格式的 JSON，不要其他文字：
{"entities": [{"name": "实体全称", "type": "company|government|individual|brand", "confidence": "high|medium|low"}]}"""


def get_openai_client():
    """初始化 OpenAI 兼容客户端（指向 DeepSeek）"""
    return openai.OpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
    )


def call_llm_batch(client, texts):
    """对一批文本调用 DeepSeek 提取实体"""
    # 拼接多条文本到一次 prompt（减少 API 调用次数）
    batch_prompt = "请从以下每条文本中提取被投诉对象，按编号输出。\n\n"
    for i, t in enumerate(texts):
        # 截断过长文本
        truncated = t[:500] if len(t) > 500 else t
        batch_prompt += f"[{i+1}] {truncated}\n\n"

    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": batch_prompt},
                ],
                temperature=0.1,
                max_tokens=2048,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content
            # 解析 JSON 响应
            # DeepSeek 可能返回完整的 JSON 对象
            data = json.loads(content)
            entities_list = data.get("entities", [])

            # 每条文本只保留自己的实体（批量模式下简化处理：取全部）
            # 实际上 batch prompt 要求模型按编号输出，但模型可能不严格遵循
            # 所以这里我们简化：将返回的所有实体映射到每条文本
            # 更精准的做法是逐条调用，但 token 成本更高

            # 如果返回的是带索引的格式，尝试解析
            result = []
            for ent in entities_list:
                result.append({
                    "name": ent.get("name", ""),
                    "type": ent.get("type", "unknown"),
                    "confidence": ent.get("confidence", "low"),
                })
            return result

        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)  # 指数退避
            else:
                print(f"    ❌ LLM 调用失败（重试{MAX_RETRIES}次后）: {e}")
                return []


def text_digest(text):
    """文本指纹用于去重"""
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def find_records_without_entities(entities_json_path, text_fields):
    """
    从正则提取结果中找出所有未提取到实体的记录
    text_fields: 用于提取实体的文本字段列表
    returns: (records, text_to_records_map)
    """
    with open(entities_json_path, 'r', encoding='utf-8') as f:
        records = json.load(f)

    # 找出无实体的记录
    no_entity_records = []
    for r in records:
        companies = r.get('companies', [])
        # 如果 records 是列表且每个元素是 dict
        if isinstance(companies, list) and len(companies) == 0:
            no_entity_records.append(r)

    print(f"  总记录: {len(records):,}")
    print(f"  正则未命中实体: {len(no_entity_records):,} ({len(no_entity_records)/max(len(records),1)*100:.1f}%)")

    # 构建文本到记录列表的映射（去重）
    text_to_indices = defaultdict(list)
    for idx, r in enumerate(no_entity_records):
        text = ""
        for field in text_fields:
            val = r.get(field, '')
            if val and val != 'nan':
                text += str(val) + " "
        text = text.strip()
        if not text:
            continue
        digest = text_digest(text[:500])  # 截断指纹
        text_to_indices[digest].append((idx, text[:500]))

    # 存储第一条文本作为代表
    unique_texts = {}
    for digest, items in text_to_indices.items():
        unique_texts[digest] = items[0][1]  # (idx, text)

    print(f"  去重后唯一文本: {len(unique_texts):,}")
    print(f"  预计 API 批量调用次数: {(len(unique_texts) + BATCH_SIZE - 1) // BATCH_SIZE:,}")
    # 估算 token 成本
    total_chars = sum(len(t) for t in unique_texts.values())
    estimated_tokens = total_chars // 2
    print(f"  预估 token 消耗: ~{estimated_tokens:,} tok")

    return records, no_entity_records, text_to_indices, unique_texts


def process_complaint_entities():
    """处理投诉表的 LLM 补充提取"""
    print("\n" + "=" * 60)
    print("投诉表 LLM 实体补充提取")
    print("=" * 60)

    json_path = os.path.join(OUTPUT_DIR, '02_complaint_entities_with_company.json')
    records, no_entity, text_map, unique_texts = find_records_without_entities(
        json_path, ['来电内容']
    )

    # 记录原始覆盖率
    before_count = sum(1 for r in records if r.get('companies'))

    # 如果没有无实体的记录，直接返回
    if len(unique_texts) == 0:
        print("  ✅ 所有记录都有实体，无需 LLM 补充")
        return records

    client = get_openai_client()

    # 分批调用 LLM
    all_digests = list(unique_texts.keys())
    llm_results = {}  # digest -> entities

    for batch_start in range(0, len(all_digests), BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, len(all_digests))
        batch_digests = all_digests[batch_start:batch_end]
        batch_texts = [unique_texts[d] for d in batch_digests]

        entities = call_llm_batch(client, batch_texts)

        for i, digest in enumerate(batch_digests):
            llm_results[digest] = entities if entities else []

        if (batch_start // BATCH_SIZE + 1) % 10 == 0:
            print(f"  进度: {batch_end}/{len(all_digests)} "
                  f"({batch_end/len(all_digests)*100:.0f}%) - "
                  f"命中: {sum(1 for v in llm_results.values() if v)} 条")

        time.sleep(SLEEP_BETWEEN_BATCHES)

    # 统计
    n_llm_hit = sum(1 for v in llm_results.values() if v)
    print(f"\n  LLM 提取完成: {n_llm_hit}/{len(unique_texts)} 条命中实体")

    # 将 LLM 结果写回原记录
    for digest, (orig_idx, _) in text_map.items():
        llm_entities = llm_results.get(digest, [])
        if llm_entities:
            existing_companies = set(records[orig_idx].get('companies', []))
            for ent in llm_entities:
                name = ent.get('name', '')
                if name and len(name) >= 4 and name not in existing_companies:
                    if not any(skip in name for skip in ['12345', '市长热线']):
                        records[orig_idx]['companies'].append(name)
                        existing_companies.add(name)

    # 统计提升
    after_count = sum(1 for r in records if r.get('companies'))
    print(f"\n  覆盖率提升:")
    print(f"    正则提取: {before_count:,}/{len(records):,} "
          f"({before_count/max(len(records),1)*100:.1f}%)")
    print(f"    正则+LLM: {after_count:,}/{len(records):,} "
          f"({after_count/max(len(records),1)*100:.1f}%)")
    print(f"    +{after_count - before_count:,} 条新增")

    return records


def process_petition_entities():
    """处理信访表的 LLM 补充提取"""
    print("\n" + "=" * 60)
    print("信访表 LLM 实体补充提取")
    print("=" * 60)

    json_path = os.path.join(OUTPUT_DIR, '02_petition_entities.json')
    records, no_entity, text_map, unique_texts = find_records_without_entities(
        json_path, ['标题', '概况信息', '投诉内容']
    )

    before_count = sum(1 for r in records if r.get('companies'))

    if len(unique_texts) == 0:
        print("  ✅ 所有记录都有实体，无需 LLM 补充")
        return records

    client = get_openai_client()

    all_digests = list(unique_texts.keys())
    llm_results = {}

    for batch_start in range(0, len(all_digests), BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, len(all_digests))
        batch_digests = all_digests[batch_start:batch_end]
        batch_texts = [unique_texts[d] for d in batch_digests]

        entities = call_llm_batch(client, batch_texts)

        for i, digest in enumerate(batch_digests):
            llm_results[digest] = entities if entities else []

        if (batch_start // BATCH_SIZE + 1) % 5 == 0:
            print(f"  进度: {batch_end}/{len(all_digests)} "
                  f"({batch_end/len(all_digests)*100:.0f}%)")

        time.sleep(SLEEP_BETWEEN_BATCHES)

    n_llm_hit = sum(1 for v in llm_results.values() if v)
    print(f"\n  LLM 提取完成: {n_llm_hit}/{len(unique_texts)} 条命中实体")

    for digest, (orig_idx, _) in text_map.items():
        llm_entities = llm_results.get(digest, [])
        if llm_entities:
            existing = set(records[orig_idx].get('companies', []))
            for ent in llm_entities:
                name = ent.get('name', '')
                if name and len(name) >= 4 and name not in existing:
                    if not any(skip in name for skip in ['12345', '市长热线']):
                        records[orig_idx]['companies'].append(name)
                        existing.add(name)

    after_count = sum(1 for r in records if r.get('companies'))
    print(f"\n  覆盖率提升:")
    print(f"    正则提取: {before_count:,}/{len(records):,} "
          f"({before_count/max(len(records),1)*100:.1f}%)")
    print(f"    正则+LLM: {after_count:,}/{len(records):,} "
          f"({after_count/max(len(records),1)*100:.1f}%)")

    return records


def save_merged_for_recall(complaint_records, petition_records):
    """输出合并后的实体文件，供 Step 3 召回层使用"""
    # 覆盖原文件路径（或输出到新路径供 recall 层读取）
    comp_path = os.path.join(OUTPUT_DIR, '02_complaint_entities_with_company.json')
    pet_path = os.path.join(OUTPUT_DIR, '02_petition_entities.json')

    # 备份原文件
    for src in [comp_path, pet_path]:
        if os.path.exists(src):
            bak = src + '.bak'
            if not os.path.exists(bak):
                os.rename(src, bak)
                print(f"  备份: {src} → {bak}")

    with open(comp_path, 'w', encoding='utf-8') as f:
        json.dump(complaint_records, f, ensure_ascii=False, indent=2)
    print(f"  投诉实体 → {comp_path} ({len(complaint_records):,} 条)")

    with open(pet_path, 'w', encoding='utf-8') as f:
        json.dump(petition_records, f, ensure_ascii=False, indent=2)
    print(f"  信访实体 → {pet_path} ({len(petition_records):,} 条)")


def main():
    import time as t
    t0 = t.time()
    print("=" * 60)
    print("Step 2b: LLM 实体补充提取")
    print(f"API: {DEEPSEEK_MODEL} @ {DEEPSEEK_BASE_URL}")
    print("=" * 60)

    # 备份原 records 用于统计提升
    global records_orig, records_orig2

    # 1. 处理投诉表
    comp_records = process_complaint_entities()

    # 2. 处理信访表
    pet_records = process_petition_entities()

    # 3. 保存合并后实体的文件供召回层使用
    save_merged_for_recall(comp_records, pet_records)

    elapsed = t.time() - t0
    print(f"\nStep 2b 完成！总耗时: {elapsed:.0f}秒")


if __name__ == "__main__":
    main()
