# 投诉转信访匹配分析 Web MVP

本工具用于将“数据源上传 → 召回层处理 → 上传标注文件 → 模型训练 → 模型推理 → 输出报告”固化为本机单用户 Web 流程。

## 技术栈

- 后端：Python FastAPI
- 存储：SQLite
- 前端：简单 HTML + Vue 3 CDN
- 数据处理：pandas / openpyxl

## MVP 范围

已实现：

- 任务创建与任务列表
- 投诉数据、信访数据、标注文件上传
- Excel/CSV 基础元数据读取
- 关键字段校验
- 推理结果 CSV 生成 Excel + HTML 报告
- 召回、训练、推理 API 入口预留

待接入：

- 复用 `code/02_entity_extraction.py` 和 `code/03_recall_layer.py` 的任务目录适配器
- 复用 `code/05_feature_engineering.py` 和 `code/06_xgboost_model.py` 的训练适配器
- 复用 `code/07_full_inference.py` 的推理适配器
- 复用 `code/build_html_report.py` 的高级可视化报告

## 启动

```powershell
python -m uvicorn webapp.app:app --reload --host 127.0.0.1 --port 8000
```

打开：

```text
http://127.0.0.1:8000
```

## 测试

```powershell
pytest -q tests\test_mvp_webapp.py
```

## 运行目录

默认运行数据保存在：

```text
web_runtime/
```

可通过环境变量覆盖：

- `CTP_WEBAPP_DATA_DIR`
- `CTP_WEBAPP_DB_PATH`
