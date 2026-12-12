test:
	python -m pytest -q tests

figures:
	python analyze.py all --runs runs --tuning tuning --targets targets.json --out results
