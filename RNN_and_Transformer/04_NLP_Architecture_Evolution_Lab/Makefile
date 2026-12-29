.PHONY: test smoke report
test:
	python -m unittest discover -s tests -v
smoke:
	bash experiments/run_all.sh --profile smoke
report:
	python scripts/build_report.py
