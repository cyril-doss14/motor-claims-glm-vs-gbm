.PHONY: setup run test
setup:
	python -m pip install -r requirements.txt
run:
	python -m src.run
test:
	python -m pytest -q
