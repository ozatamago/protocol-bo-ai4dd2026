PUBLISH_DIR := /home/ozatamago/program/mnt_mac/Bayesian_Optimization_of_Protocols
PUBLISH_PDF := $(PUBLISH_DIR)/Bayesian_Optimization_of_Protocols.pdf

.PHONY: paper clean

paper:
	mkdir -p build
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
	mkdir -p "$(PUBLISH_DIR)"
	cp build/main.pdf "$(PUBLISH_PDF)"

clean:
	latexmk -C -outdir=build main.tex
