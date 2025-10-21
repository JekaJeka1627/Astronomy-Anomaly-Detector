
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir -U pip setuptools wheel && \
    pip install --no-cache-dir -e .

COPY src ./src
COPY scripts ./scripts
COPY data ./data

EXPOSE 8501
CMD ["streamlit", "run", "scripts/label_app.py", "--", "--run_dir", "data/runs/dev"]
