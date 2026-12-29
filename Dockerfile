FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.lock.txt .
RUN pip install --no-cache-dir -r requirements.lock.txt
COPY backend backend
COPY config config
COPY scripts scripts
ENV PYTHONPATH=/app/backend
CMD ["python", "-m", "uvicorn", "graphguard.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
