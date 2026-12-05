# Production reproducible container for Yubi Challenge Problem 3
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

WORKDIR /app

RUN pip install --no-cache-dir uv==0.13.7

# Copy dependency manifest and lockfile first for layer caching
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY tests ./tests
COPY .streamlit ./.streamlit

# Strictly frozen reproducible dependency install
RUN uv sync --frozen --no-dev

# Default one-command execution routine (< 3 min): run benchmark & generate reports
CMD ["uv", "run", "--no-sync", "--no-dev", "mm-run", "--seeds", "42", "101", "2026"]
