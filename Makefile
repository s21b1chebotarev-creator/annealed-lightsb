export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export MPLBACKEND = Agg
PYTHON ?= python3
WORKERS ?= 2

.PHONY: test pilot synthetic benchmark ffhq report paper all
test:
	$(PYTHON) -m unittest -v
	$(PYTHON) experiment.py --smoke
pilot:
	$(PYTHON) experiment.py --workers $(WORKERS)
synthetic: pilot
	$(PYTHON) experiment.py --study fresh --workers $(WORKERS)
	$(PYTHON) experiment.py --study target --workers $(WORKERS)
benchmark:
	$(PYTHON) fetch_data.py benchmark
	$(PYTHON) experiment.py --study benchmark --workers $(WORKERS)
ffhq:
	$(PYTHON) fetch_data.py ffhq
	$(PYTHON) ffhq.py --workers $(WORKERS)
report:
	$(PYTHON) analyze.py
	$(PYTHON) figures.py
paper:
	cd paper && pdflatex -halt-on-error -interaction=batchmode main.tex && pdflatex -halt-on-error -interaction=batchmode main.tex
	cd paper && pdflatex -halt-on-error -interaction=batchmode main-ru.tex && pdflatex -halt-on-error -interaction=batchmode main-ru.tex
all: test synthetic benchmark ffhq
	$(MAKE) report paper
