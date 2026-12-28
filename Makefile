PYTHON ?= python3
PYFLAGS ?= -B

.PHONY: all figures report audit safety check-image test package-code package-report clean

all: figures report

figures:
	$(PYTHON) $(PYFLAGS) figures/scripts/make_all_figures.py

report:
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
	cp report/main.pdf report.pdf

# audit_numbers.py needs report data/, report/, and matplotlib>=3.7 (pip install -r requirements.txt).
# Include check-image in audit only when image/Dockerfile exists (absent from report source ZIP).
audit: safety $(if $(wildcard image/Dockerfile),check-image,)
	$(PYTHON) $(PYFLAGS) scripts/audit_numbers.py

safety:
	$(PYTHON) $(PYFLAGS) scripts/check_public_safety.py

check-image:
	$(PYTHON) $(PYFLAGS) scripts/check_image_redlines.py image/Dockerfile

# Full checkout: needs matplotlib>=3.7 (test_audit_numbers runs audit_numbers.py).
# Code Software ZIP: excludes test_audit_numbers.py, so `make test` there is stdlib-only.
test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) $(PYFLAGS) -m unittest discover -s tests -t .

package-code:
	$(PYTHON) $(PYFLAGS) scripts/build_code_package.py --out dist/DPA4C_S5000_v9af_Code.zip

package-report:
	$(PYTHON) $(PYFLAGS) scripts/build_zenodo_package.py --out dist/report-zenodo

clean:
	cd report && latexmk -C main.tex
	rm -f report.pdf
	rm -rf build dist
