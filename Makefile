.PHONY: install test eval web api chat docker

install:
	pip install -r requirements.txt && pip install -e .

test:
	pytest -q

eval:
	python eval/run_eval.py

web:
	python scripts/build_web_index.py

api:
	PYTHONPATH=src uvicorn app.main:app --reload

chat:
	PYTHONPATH=src python -m docqa.cli corpus

docker:
	docker build -t docqa . && docker run -p 8000:8000 docqa
