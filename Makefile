# Regenerate the paper's tables and figures from committed run records.
# OUT defaults to results/step8; pass OUT=scratch/check to verify without touching committed outputs.
PY ?= python
OUT ?= results/step8

test:
	$(PY) -m pytest -q tests

figures:
	MPLCONFIGDIR=scratch/mpl $(PY) analyze.py all --runs runs/primary_v1 --tuning tuning/base_v1 --followups tuning/followups_v1 --best best_configs_primary.json --targets targets.json --out $(OUT)
	$(PY) hypotheses.py --followups tuning/followups_v1 --out $(OUT)
	$(PY) diagnostics.py --runs runs/primary_v1 --out $(OUT)

.PHONY: test figures
