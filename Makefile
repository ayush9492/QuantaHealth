.PHONY: help install data train-classical train-hybrid train-all api dashboard mlflow test clean docker-up docker-down

help:
	@echo "QuantaHealth — common tasks"
	@echo ""
	@echo "  install          Install Python deps (assumes conda env with rdkit)"
	@echo "  data             Download DDInter + fetch SMILES + featurize + split"
	@echo "  train-classical  Train classical PyTorch baseline"
	@echo "  train-hybrid     Train hybrid quantum-classical model"
	@echo "  train-all        Train both"
	@echo "  api              Run FastAPI service"
	@echo "  dashboard        Run Streamlit dashboard"
	@echo "  mlflow           Open MLflow UI"
	@echo "  test             Run pytest"
	@echo "  clean            Remove __pycache__ and build artifacts"
	@echo "  docker-up        docker-compose up"
	@echo "  docker-down      docker-compose down"

install:
	pip install -r requirements.txt

data:
	python -m src.data.prepare

train-classical:
	python -m src.models.train --model classical

train-hybrid:
	python -m src.models.train --model hybrid

train-all: train-classical train-hybrid

api:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

dashboard:
	streamlit run src/dashboard/app.py

mlflow:
	mlflow ui --port 5000

test:
	pytest tests/ -v

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +

docker-up:
	docker-compose up --build

docker-down:
	docker-compose down