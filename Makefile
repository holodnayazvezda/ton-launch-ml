PYTHON ?= python3

.PHONY: demo metrics plan test verify check audit refit
demo:
	$(PYTHON) -ISB ton_v3_plus_start.py --mvp --explain
metrics:
	$(PYTHON) -ISB scripts/metrics.py
plan:
	$(PYTHON) -ISB scripts/collect.py plan
test:
	$(PYTHON) -ISB -m unittest discover -s tests -t . -v
verify:
	$(PYTHON) -ISB scripts/verify.py
check:
	$(PYTHON) -ISB scripts/check_release.py
audit:
	$(PYTHON) -IB scripts/audit_pipeline.py
refit:
	$(PYTHON) -IB scripts/check_release.py --refit
