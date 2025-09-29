SHELL := /bin/bash

.PHONY: up down logs ingest

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f api ui

ingest:
	docker compose run --rm api python -m app.ingest
