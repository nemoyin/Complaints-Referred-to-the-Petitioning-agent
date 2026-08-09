FROM python:3.12-slim

WORKDIR /app

# 安装依赖
COPY requirements.txt .
RUN pip install --no-cache-dir --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt

# 复制应用代码和模型
COPY webapp/ ./webapp/
COPY models/ ./models/

# 创建运行时数据目录
RUN mkdir -p web_runtime

EXPOSE 8000

ENV CTP_WEBAPP_DATA_DIR=/app/web_runtime

CMD ["python", "-m", "uvicorn", "webapp.app:app", "--host", "0.0.0.0", "--port", "8000"]
