test:
	python -m pytest -q tests

figures:
	python analyze.py all --runs runs/primary_v1 --tuning tuning/base_v1 --targets targets.json --out results/primary_v1
