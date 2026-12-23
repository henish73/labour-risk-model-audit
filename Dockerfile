# Public demo: the built React app and the FastAPI service in one container.
FROM node:22-alpine AS web
WORKDIR /web
COPY prototype/frontend/package.json prototype/frontend/package-lock.json ./
RUN npm ci --legacy-peer-deps
COPY prototype/frontend/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY prototype/backend/ prototype/backend/
COPY data/processed/ai_labor_paradox_ultimate_gist.csv data/processed/ai_labor_paradox_ultimate_gist.csv
COPY --from=web /web/dist web
RUN printf 'from fastapi.staticfiles import StaticFiles\nfrom main import app\napp.mount("/", StaticFiles(directory="/app/web", html=True), name="web")\n' > prototype/backend/serve.py \
 && useradd -m app
USER app
WORKDIR /app/prototype/backend
CMD uvicorn serve:app --host 0.0.0.0 --port ${PORT:-8080}
