FROM node:22-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci --no-fund --no-audit
COPY frontend/ ./
RUN VITE_PUBLIC_DEMO=true npm run build

FROM python:3.14-slim-bookworm AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PORT=10000
WORKDIR /app
COPY .github/ci-constraints.txt /tmp/constraints.txt
RUN pip install --only-binary=:all: --no-cache-dir -c /tmp/constraints.txt fastapi uvicorn websockets numpy \
    && pip check && useradd --system --uid 10001 --no-create-home demo
COPY simulation/ simulation/
COPY schedulers/ schedulers/
COPY workload/ workload/
COPY backend/ backend/
COPY frontend/src/console/data/traces.json frontend/src/console/data/traces.json
COPY --from=ui /ui/dist frontend/dist
USER 10001
EXPOSE 10000
CMD ["sh", "-c", "exec python -m uvicorn backend.demo:app --host 0.0.0.0 --port \"$PORT\" --workers 1 --no-proxy-headers --ws websockets-sansio --ws-max-size 1024 --ws-max-queue 2 --limit-concurrency 64 --no-access-log --timeout-keep-alive 5"]
