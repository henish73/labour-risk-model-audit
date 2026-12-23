# Build from the repository root:  docker build -f prototype/backend/Dockerfile .
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Same layout as the repo: main.py resolves ../../data/processed relative to itself.
COPY prototype/backend/ prototype/backend/
COPY data/processed/ai_labor_paradox_ultimate_gist.csv data/processed/ai_labor_paradox_ultimate_gist.csv

WORKDIR /app/prototype/backend
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
