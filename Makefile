
.PHONY: setup test lint format run label docker-build

setup:
	uv venv || python -m venv .venv
	. .venv/bin/activate && uv pip install -e . || pip install -e .

test:
	pytest -q

lint:
	echo "add linters here"

format:
	echo "add formatters here"

run:
	python scripts/run_pipeline.py --input data/samples --out data/runs/dev

label:
	streamlit run scripts/label_app.py -- --run_dir data/runs/dev

docker-build:
	docker build -t nsa:dev .
