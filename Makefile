.PHONY: run test bench serve docker-build docker-run

run:
	python -m pytest -q
	python -m src.cli run --calls 100000

test:
	python -m pytest -v

bench:
	python -m src.cli run --calls 100000

serve:
	python -m src.cli serve --host 0.0.0.0 --port 8000

docker-build:
	docker build -t sentinelvoice:latest .

docker-run: docker-build
	docker run --rm sentinelvoice:latest
