PDFLATEX ?= pdflatex
PLOT_PYTHON ?= python3
PDF_PYTHON ?= $(PLOT_PYTHON)

.PHONY: all poster figures diagram
all: poster

poster:
	mkdir -p .build
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=.build poster.tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=.build poster.tex
	cp .build/poster.pdf poster.pdf

figures:
	$(PLOT_PYTHON) scripts/plot_figures.py

diagram: poster
	$(PDF_PYTHON) scripts/export_decoder_diagram.py
