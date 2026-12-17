# Project RAG chat webapp — build context MUST be the parent directory of
# both Project_RAG/ and yukta/, since yukta is a sibling local
# package this image needs to install. See docker-compose.yml at that level
# (build.context: .., build.dockerfile: Project_RAG/Dockerfile).
# ── Frontend (React + Vite): built here, only the static output ships ───────
FROM node:20-slim AS frontend
WORKDIR /frontend
COPY Project_RAG/frontend/package.json Project_RAG/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY Project_RAG/frontend/ ./
RUN npm run build

FROM python:3.11-slim

WORKDIR /app

# psycopg2-binary + minio + requests-family packages don't need a compiler,
# but keep a minimal build toolchain in case a transitive dep needs one --
# removed again in the same layer to keep the final image small.
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
    && rm -rf /var/lib/apt/lists/*

# ── yukta (local editable dependency, sibling directory in the build context) ──
COPY yukta/ /app/yukta/
RUN pip install --no-cache-dir -e /app/yukta

# ── Project_RAG app code ──────────────────────────────────────────────────────
# Paths below updated 2026-08-26: Project_RAG's contents were moved down into a
# RAG/ subdirectory (config.py, webapp/, etc. all now live at Project_RAG/RAG/*,
# not Project_RAG/* directly) -- these COPY paths pointed at the pre-move
# locations and silently broke the build (and, before that, silently baked in
# a stale pre-move image whose config.py/.env never matched the real repo --
# see the .dockerignore note on the .env fix that was needed alongside this).
COPY Project_RAG/deploy/requirements-docker.txt /app/Project_RAG/deploy/requirements-docker.txt
RUN pip install --no-cache-dir -r /app/Project_RAG/deploy/requirements-docker.txt

COPY Project_RAG/backend/ /app/Project_RAG/backend/
COPY --from=frontend /frontend/dist /app/Project_RAG/frontend/dist

# Same invocation shape as running it locally (cd webapp && uvicorn server:app)
# -- server.py itself inserts its parent (Project_RAG/RAG) onto sys.path and
# chdirs there, so config.py's .env lookup and every "import ragcore_pipeline"
# etc. resolve exactly like the bare-metal run already verified working.
WORKDIR /app/Project_RAG/backend

# .env is intentionally NOT baked into the image (real DB/LLM credentials) --
# supplied at `docker run`/compose time via env_file or environment:.
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/Project_RAG/backend

EXPOSE 8600

CMD ["python", "-m", "uvicorn", "ragcore.web.server:app", "--host", "0.0.0.0", "--port", "8600"]
