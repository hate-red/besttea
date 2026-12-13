FROM python:3.14-slim
RUN --mount=type=cache,target=/root/.cache/pip pip install uv==0.13.12

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,id=besttea-uv,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-install-project --link-mode=copy

COPY alembic.ini ./
COPY app/ ./app/
COPY ml/ ./ml/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
