.PHONY: setup test lint run ui docker-build docker-run

setup:
	uv sync --frozen

test:
	uv run --no-sync pytest -v

lint:
	uv run --no-sync ruff check src tests

run:
	test -d .venv || uv sync --frozen
	uv run --no-sync pytest -q
	uv run --no-sync mm-run --seeds 42 101 2026

ui:
	uv run --no-sync streamlit run src/adversarial_mm/ui/app.py

docker-build:
	docker build -t yubi-adversarial-mm .

docker-run:
	docker run --rm yubi-adversarial-mm
