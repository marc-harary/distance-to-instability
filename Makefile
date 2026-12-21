.PHONY: help setup verify quick full venue certificates proofs paper short-paper all clean-reproduced

PYTHON ?= python3
VENV ?= .venv

help:
	@$(PYTHON) experiments/reproduce.py --help

setup:
	$(PYTHON) -c 'import sys; assert sys.version_info[:2] == (3, 11), "reproduction requires Python 3.11"'
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/python -m pip install --upgrade pip==24.0
	$(VENV)/bin/python -m pip install -r experiments/requirements-lock.txt

verify:
	$(PYTHON) experiments/reproduce.py verify

quick:
	$(PYTHON) experiments/reproduce.py quick

full:
	$(PYTHON) experiments/reproduce.py full

venue:
	$(VENV)/bin/python experiments/run_venue_suite.py

certificates:
	$(PYTHON) experiments/reproduce.py certificates

proofs:
	$(PYTHON) experiments/reproduce.py proofs

paper:
	$(PYTHON) experiments/reproduce.py paper

short-paper:
	mkdir -p output/pdf
	cd paper && SOURCE_DATE_EPOCH=1795608000 FORCE_SOURCE_DATE=1 latexmk -g -pdf -interaction=nonstopmode -halt-on-error -outdir=../output/pdf short_theory_paper.tex

all:
	$(PYTHON) experiments/reproduce.py all

clean-reproduced:
	@echo "Remove experiments/reproduced-results manually after inspecting it."
