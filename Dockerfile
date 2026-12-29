FROM python:3.11-slim

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY api/ api/
COPY src/ranking.py src/ranking.py
COPY data/analysis_results.json data/analysis_results.json
COPY data/chunks.json data/chunks.json

ENV LLM_BACKEND=mock
EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
