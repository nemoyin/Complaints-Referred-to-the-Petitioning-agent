# 投诉转信访匹配分析平台

> 版本: v2.2 | 基于 BGE-small + XGBoost 的智能匹配引擎，量化"投诉→信访"转化规律

---

## 一、业务背景

政府治理中，市民通过12345热线投诉后，部分问题未在投诉阶段有效解决，升级为信访（网上信访、领导信箱、国家信访局等渠道）。本平台通过 NLP + 机器学习自动发现"同一事件"的投诉-信访匹配对，为治理决策提供数据支撑。

### 数据概况

| 数据源 | 规模 | 时间跨度 |
|--------|------|----------|
| 12345投诉表 | n万条（排重后m万） | 2022-2026 |
| 信访信息表 | n万条 | 2023-2026 |

> 注：投诉表和信访表**没有直接外键关联**，需从非结构化文本中自动匹配。

---

## 二、匹配定义

匹配 = 以下三个维度综合判定，XGBoost 机器学习融合：

| 维度 | 定义 | 量化方法 |
|------|------|----------|
| 被投诉主体相同 | 指向同一企业/机构 | 企业名正则提取 + 精确/模糊匹配 |
| 诉求相同 | 投诉和信访诉求一致 | BGE 语义向量余弦相似度（GPU加速） |
| 事件事实相同 | 描述同一纠纷事件 | BGE 全文本语义向量余弦相似度（GPU加速） |

---

## 三、算法架构：四阶段流水线

```
全量投诉表 × 全量信访表
        │
  ① 召回层：多路规则粗筛
        │  精确企业匹配 + TF-IDF模糊匹配 + 地址匹配
        │  时间窗: 投诉在信访前30-360天
        ▼
  ② 标注层：人工打标
        │  分层采样，在线标注工具
        ▼
  ③ 建模层：特征工程 + XGBoost
        │  BGE-small-zh-v1.5 (512维, GPU) → 余弦相似度 → 3维特征
        │  XGBoost 二分类 → 匹配概率(0-1)
        ▼
  ④ 应用层：Web平台在线推理 + 9维分析报告 + 预警
```

### 召回层优化

- **多路召回**：精确企业匹配 + TF-IDF批量模糊匹配 + 地址匹配
- **时间窗过滤**：投诉在信访前 30~360 天
- **去重处理**：按工单编号去重，保留首条
- **批量优化**：TF-IDF 预过滤 → Top-200 候选 → rapidfuzz 精排，比较次数降低 350x

### 特征工程

| 特征 | 方法 | 说明 |
|------|------|------|
| entity_similarity | 企业名精确/模糊匹配分数 | 被投诉主体一致性 |
| demand_similarity | BGE-small 编码诉求段落 | 诉求语义相似度 |
| event_similarity | BGE-small 编码全文 | 事件事实语义相似度 |

**编码优化**：唯一文本去重（仅编码不同的文本，查表映射）→ BGE 编码量降低约 85%。

### 模型训练

XGBoost 二分类器，5折交叉验证评估。特征重要性：entity_similarity > event_similarity > demand_similarity。

---

## 四、Web 平台

### 技术栈

| 组件 | 选型 |
|------|------|
| 后端 | Python FastAPI (uvicorn) |
| 前端 | Vue 3 CDN + FontAwesome |
| 存储 | SQLite + 文件系统 |
| 文本向量化 | BGE-small-zh-v1.5 (Sentence-BERT) |
| 分类器 | XGBoost |
| GPU加速 | PyTorch + CUDA |

### 功能模块

| 功能 | 说明 |
|------|------|
| **Dashboard** | 系统指标总览 |
| **推理任务** | 上传数据 → 异步推理（4步骤进度面板+实时日志）→ 报告生成 |
| **匹配对管理** | 多维度排序/过滤/分页，按风险等级/匹配类型/领域筛选 |
| **9维分析报告** | 转化率、时间分布、投诉次数、年龄分布、高频词、登记层级、化解率、重复访、层级变化 |
| **模型管理** | 模型列表、特征重要性查看、模型训练入口 |
| **模型评估** | AUC/ROC曲线、混淆矩阵、交叉验证、特征重要性可视化 |
| **单条预测** | 输入投诉文本即时预测转化概率（支持模型选择，无模型时降级为启发式规则） |
| **PDF导出** | 报告导出为 PDF |
| **标注工具** | HTML 双模式标注，支持在线标注和 Excel 批量导入 |

### 启动方式

#### 本地启动

```bash
pip install -r requirements.txt
python -m uvicorn webapp.app:app --host 0.0.0.0 --port 8000 --reload
```

访问 `http://localhost:8000`

#### Docker 部署

```bash
# 构建镜像
docker build -t complaint-petition-matcher .

# 运行容器（挂载模型和数据目录）
docker run -d \
  --name complaint-matcher \
  -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/web_runtime:/app/web_runtime \
  complaint-petition-matcher
```

**Dockerfile 说明**：
- 基础镜像：`python:3.12-slim`
- 工作目录：`/app`
- 暴露端口：`8000`
- 数据目录：通过环境变量 `CTP_WEBAPP_DATA_DIR=/app/web_runtime` 指定
- `.dockerignore` 已排除原始数据文件（`*.xlsx`/`*.xls`/`*.csv`）、日志、测试和输出产物，镜像仅含代码和模型

**部署注意事项**：
- 模型文件（`models/*.pkl`）需在构建时打入镜像或运行时挂载
- 运行时数据（`web_runtime/`）建议挂载到宿主机以持久化任务记录和 SQLite 数据库
- GPU 环境需额外安装 CUDA 版本的 PyTorch，Dockerfile 默认使用 CPU 版本
- 如需 GPU 推理，将基础镜像替换为 `nvidia/cuda:12.1-runtime-ubuntu22.04` 并安装对应 PyTorch

---

## 五、标注工具

平台内置 HTML 双模式标注工具，用于对召回候选对进行人工打标，生成模型训练所需的标注数据集。

### 访问方式

- **Web 平台集成**：启动服务后访问 `/labeling` 路径
- **离线使用**：直接用浏览器打开 `code/04_labeling_tool.html`

### 两种标注模式

| 模式 | 说明 | 适用场景 |
|------|------|----------|
| **模式A：在线标注** | 左右对比视图，逐条显示投诉和信访内容，键盘快捷键操作 | 实时标注、快速审查 |
| **模式B：批量导入** | 导出 Excel 模板，离线标注后批量导入系统 | 多人协作、大批量标注 |

### 键盘快捷键（模式A）

| 快捷键 | 操作 |
|--------|------|
| `→` / `↓` | 跳过（不标注） |
| `1` | 标记为"匹配" |
| `0` | 标记为"不匹配" |

### 标注数据用途

标注数据保存为 CSV 格式（`complaint_id, petition_id, label`），用于：
- XGBoost 二分类模型训练
- 模型评估（AUC / Precision / Recall / F1）
- 后续推理任务的标签校验

### API

| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/tasks/{id}/pairs/labeling` | GET | 获取待标注候选对（支持分页） |
| `/api/tasks/{id}/labels` | POST | 保存标注结果 |
| `/api/samples/labels-template` | GET | 下载标注模板结构 |

---

## 六、单条投诉预测

输入单条投诉文本，即时预测其转化为信访的概率，无需完整推理流程。支持模型校准和纯启发式两种模式。

### 预测模型

```
probability = w₁ × domain_rate + w₂ × entity_risk + w₃ × keyword_risk
```

- **domain_rate**：投诉文本所属领域的历史信访转化率（从已有任务数据中学习）
- **entity_risk**：基于文本中可提取的企业/机构名称判断风险（无可识别实体 → 更高风险）
- **keyword_risk**：基于领域风险关键词匹配数量评分（如"拖欠""跑路""欺诈"等）
- **文本长度修正**：长文本（>1000字）信息更充分，概率微调

### 两种模式

| 模式 | 说明 |
|------|------|
| **启发式模式**（默认） | 固定权重 0.4/0.3/0.3，不依赖模型文件 |
| **模型校准模式** | 选择已训练的 XGBoost 模型，提取特征重要性（entity / demand / event）映射为权重 |

### 风险等级

| 概率范围 | 风险等级 |
|----------|----------|
| ≥ 0.7 | 🔴 高风险 |
| 0.3 – 0.7 | 🟡 中风险 |
| < 0.3 | 🟢 低风险 |

### API

| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/predict/single` | POST | 单条预测 `{complaint_text, model_name}` |
| `/api/predict/batch` | POST | 批量预测 `{complaints: [...]}` |

---

## 七、项目结构

```
├── webapp/                # Web 平台主应用
│   ├── app.py             # FastAPI 应用入口 + 全部 API
│   ├── pipeline.py        # 四阶段流水线（召回/特征/推理/报告）
│   ├── single_predict.py  # 单条投诉预测（启发式+模型校准）
│   ├── domain_classifier.py # 领域分类器
│   ├── entity_extractor.py  # 企业名实体提取
│   ├── reports.py         # 9维分析报告生成
│   ├── model_eval.py      # 模型评估
│   ├── report_pdf.py      # PDF导出
│   ├── schemas.py         # Pydantic 请求模型
│   ├── config.py          # 配置管理
│   ├── static/            # Vue 3 前端
│   │   ├── index.html     # 单页应用
│   │   └── js/            # JS 模块
│   └── templates/
├── code/                  # 离线分析脚本
│   ├── 01_data_exploration.py
│   ├── 02_entity_extraction.py
│   ├── 03_recall_layer.py
│   ├── 04_labeling_tool.html  # 标注工具
│   ├── 05_feature_engineering.py
│   ├── 06_xgboost_model.py
│   └── ...
├── models/                # 已训练模型（.pkl）
├── tests/                 # 测试
├── web_runtime/           # 运行时数据
├── data/                  # 数据集
├── outputs/               # 输出结果
└── 完整报告/              # 生成的报告文件
```

---

## 八、API 概览

| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/tasks` | GET/POST | 任务列表/创建 |
| `/api/tasks/{id}/datasets/{type}` | POST | 上传数据文件 |
| `/api/tasks/{id}/recall` | POST | 执行召回 |
| `/api/tasks/{id}/train` | POST | 执行训练 |
| `/api/tasks/{id}/inference` | POST | 执行推理 |
| `/api/tasks/{id}/inference/async` | POST | 异步推理（含进度追踪） |
| `/api/tasks/{id}/progress` | GET | 推理进度查询 |
| `/api/tasks/{id}/pairs` | GET | 匹配对列表（分页/排序/过滤） |
| `/api/tasks/{id}/report` | POST | 生成报告 |
| `/api/tasks/{id}/report/async` | POST | 异步生成增强报告 |
| `/api/tasks/{id}/report/pdf` | GET | 导出PDF报告 |
| `/api/models` | GET | 模型列表 |
| `/api/models/{name}/evaluation` | GET | 模型评估 |
| `/api/predict/single` | POST | 单条投诉预测 |
| `/api/predict/batch` | POST | 批量投诉预测 |

---

## 十、模型加载链

推理时按优先级加载模型：

1. `task/{id}/outputs/model.pkl` — 任务级已训练模型
2. `models/xgboost_matcher.pkl` — 项目级预训练模型
3. `WeightedScoreModel` — 无模型时加权评分降级（0.4×entity + 0.3×demand + 0.3×event）

