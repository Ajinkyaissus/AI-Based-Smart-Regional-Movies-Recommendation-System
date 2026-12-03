.PHONY: help install lint test validate-data train evaluate full-cycle docker-build docker-up docker-down

help:
	@echo "CineMatch MLOps & DevOps Commands:"
	@echo "  make install        Install development and model dependencies"
	@echo "  make lint           Run code quality and style checks"
	@echo "  make test           Execute pytest test suite with coverage"
	@echo "  make validate-data  Validate dataset schema and data integrity"
	@echo "  make train          Run continuous training pipeline"
	@echo "  make evaluate       Run model evaluation and quality gate"
	@echo "  make full-cycle     Run lint -> validate -> test -> train -> evaluate"
	@echo "  make docker-build   Build production docker containers"
	@echo "  make docker-up      Start full stack via docker-compose"
	@echo "  make docker-down    Stop containers"

install:
	pip install -r requirements-dev.txt

lint:
	flake8 mlops tests

test:
	pytest --cov=mlops --cov-report=term-missing tests/

validate-data:
	python run_pipeline.py validate-data

train:
	python run_pipeline.py train --strict

evaluate:
	python run_pipeline.py evaluate --strict

full-cycle:
	python run_pipeline.py full-cycle

docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down
