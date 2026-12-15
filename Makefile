PY := .venv/bin/python
.PHONY: setup ingest eda split baselines retrieval candidates ranker rerank coldstart evaluate export-web web-install web-test web-build test lint all
setup:
	python3.11 -m venv .venv
	$(PY) -m pip install -q -r requirements.txt
	$(PY) -m pip install -q -e . --no-deps
ingest:
	$(PY) -m recsys.ingest
eda:
	$(PY) -m recsys.eda
split:
	$(PY) -m recsys.split
baselines:
	$(PY) -m recsys.baselines
retrieval:
	$(PY) -m recsys.als && $(PY) -m recsys.itemknn && $(PY) -m recsys.content
candidates:
	$(PY) -m recsys.candidates
ranker:
	$(PY) -m recsys.ranker
rerank:
	$(PY) -m recsys.rerank
coldstart:
	$(PY) -m recsys.coldstart
evaluate:
	$(PY) -m recsys.evaluate
export-web:
	$(PY) -m recsys.export_web
web-install:
	cd web && npm install
web-test:
	cd web && npm run lint && npm run typecheck && npm run test && npx playwright test
web-build:
	cd web && npm run build
test:
	$(PY) -m pytest -q
lint:
	.venv/bin/ruff check src tests
all: ingest eda split baselines retrieval candidates ranker rerank coldstart evaluate export-web
