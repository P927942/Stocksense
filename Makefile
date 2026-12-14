.PHONY: install data pipeline smoke test lint app docker

install:            ## install pipeline + app dependencies
	pip install -r requirements-pipeline.txt

pipeline:           ## full run on configs/base.yaml (~35 min on 2 CPU cores), writes app_data/
	PYTHONPATH=src python -m stocksense.run --config configs/base.yaml

smoke:              ## 1-minute end-to-end check on one small category
	PYTHONPATH=src python -m stocksense.run --config configs/smoke.yaml

test:
	pytest -q

lint:
	ruff check src app tests streamlit_app.py

app:
	streamlit run streamlit_app.py

docker:
	docker build -t stocksense . && docker run -p 8501:8501 stocksense
