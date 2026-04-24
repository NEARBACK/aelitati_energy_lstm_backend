# syntax=docker/dockerfile:1.2
ARG PYTHON_VERSION=3.11

FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONBUFFERED=1

WORKDIR /app

# install dependencies with uv
RUN uv venv /app/.venv
COPY ./pyproject.toml ./uv.lock ./

RUN uv sync --frozen --no-dev

FROM python:${PYTHON_VERSION}-slim AS app

WORKDIR /app

ENV PYTHONBUFFERED=1
ENV PYTHONPATH=$PYTHONPATH:/app/src PATH=/app/.venv/bin:$PATH

COPY --from=builder /app/.venv .venv
COPY ./pyproject.toml ./uv.lock ./
COPY ./src /app/src

RUN chgrp -R 0 /app && chmod -R g=u /app


EXPOSE 8000

# Run the application
ENTRYPOINT ["uvicorn", "app:app", "--proxy-headers", "--workers=1", "--loop", "uvloop", "--http", "httptools", "--host", "0.0.0.0", "--port", "8000"]