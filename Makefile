.PHONY: all figures report audit test clean

all: figures report

figures:
	python3 figures/scripts/make_all_figures.py

report:
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
	cp report/main.pdf report.pdf

audit:
	python3 scripts/audit_numbers.py
	python3 scripts/check_public_safety.py

test:
	python3 -m unittest discover -s tests -t .

clean:
	cd report && latexmk -C main.tex
	rm -f report.pdf
	rm -rf build
