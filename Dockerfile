FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-docker.txt .

# 必须强制装 CPU 版 torch，否则会下载 CUDA!!!
RUN pip install --no-cache-dir -r requirements-docker.txt \
    && pip install --no-cache-dir "torch==2.2.2+cpu" --index-url https://download.pytorch.org/whl/cpu

COPY app ./app
COPY ft_gpt2_squad ./ft_gpt2_squad

ENV MODEL_DIR=/app/ft_gpt2_squad

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
