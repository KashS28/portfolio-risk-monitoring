.PHONY: all venv install data macro features pipeline dashboard test clean

VENV    = .venv
PYTHON  = $(VENV)/bin/python3
PIP     = $(VENV)/bin/pip

venv:
	python3 -m venv $(VENV)
	@echo "Virtual environment created."

install: venv
	$(PIP) install --upgrade pip --quiet
	$(PIP) install -r requirements.txt
	@echo "Dependencies installed."

all: install data macro pipeline test

data:
	$(PYTHON) scripts/generate_portfolio_data.py

macro:
	$(PYTHON) -c "import sys; sys.path.insert(0,'.'); from src.macro_data import generate_macro_indicators; generate_macro_indicators(save=True)"

pipeline:
	$(PYTHON) scripts/monthly_report_pipeline.py --month 2023-06

dashboard:
	$(VENV)/bin/streamlit run dashboard/app.py

test:
	$(VENV)/bin/pytest tests/ -v --tb=short

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -name ".ipynb_checkpoints" -exec rm -rf {} +

clean-all: clean
	rm -rf $(VENV)
	rm -f data/raw/*.csv
	rm -f outputs/alert_log.csv outputs/stress_test_results.csv
