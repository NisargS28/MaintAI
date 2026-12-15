FROM ghcr.io/astral-sh/uv:0.12.3 AS uv

FROM python:3.12-slim-bookworm
COPY --from=uv /uv /bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY pyproject.toml uv.lock ./
COPY ml/ ml/
COPY backend/ backend/
RUN uv sync --locked --package maintai-api --no-dev --no-editable \
    && useradd --system --create-home maintai
ENV PATH="/app/.venv/bin:$PATH"
USER maintai
EXPOSE 8000
CMD ["sh", "-c", "alembic -c backend/alembic.ini upgrade head && python -m maintai_api.seed && exec uvicorn maintai_api.main:app --host 0.0.0.0 --port 8000"]
