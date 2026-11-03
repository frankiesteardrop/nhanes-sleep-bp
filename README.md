# Habitual sleep duration and blood pressure in U.S. adults (NHANES 2021–2023)

Statistics course project, Fall 1405. **Path A (NHANES)**, individual project.
The full project plan is in [`PROJECT_CARD.md`](PROJECT_CARD.md).

> **Question.** Among U.S. adults aged 20+ (August 2021 – August 2023), how much do mean
> systolic blood pressure and hypertension prevalence differ between short (<7 h), recommended
> (7 to <9 h) and long (≥9 h) habitual sleepers? Does the difference persist after accounting for
> age, sex and BMI?

## Status

| Phase | Topic | Output | Tag |
|---|---|---|---|
| **1** | Study, data and descriptive statistics | [`reports/phase1.pdf`](reports/phase1.pdf) | `phase-1` |
| 2 | Probability and distributions | – | – |
| 3 | Sampling, estimation and inference | – | – |
| 4 | Regression, correlation, diagnostics | – | – |
| 5 | Robustness and final report | – | – |

### Phase 1 at a glance

- Six NHANES files merged one-to-one on `SEQN` (11,933 participants), giving an **analytic sample of 5,736 adults** after 6 documented inclusion steps.
- Survey weight: `WTMEC2YR` (exam weight, because exam BP is combined with interview sleep).
- **Pipeline validated:** the same code reproduces 8 published NCHS estimates (hypertension, NCHS Data Brief 511; obesity, Data Brief 508). Sample sizes match exactly, and every estimate is within 0.04 percentage points.
- Weighted hypertension prevalence is 49.0% (unweighted 55.2%). The gap comes from this cycle's age-based oversampling.
- The descriptive pattern is a small U-shape. Short sleepers average +1.8 mmHg and long sleepers +1.2 mmHg SBP versus 7–9 h sleepers (weighted), against an SD of 18 mmHg. No inferential claims are made in Phase 1.

## Reproduce

Requires Python ≥ 3.11 and, for the PDF step, Google Chrome / Chromium / Edge.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run_phase1.py          # downloads data (~6 MB), builds tables, figures, HTML and PDF
python -m pytest -q tests         # 9 unit tests
```

Or use `make all`. Use `python src/run_phase1.py --no-pdf` if no Chrome is available; then
open `reports/phase1/phase1.html` in a browser and print it to PDF. Student name and ID on the
cover page come from `project_meta.json`.

## Repository layout

```
README.md, PROJECT_CARD.md      project overview and registered project card
project_meta.json               name / student ID / repo URL shown on the report cover
requirements.txt, environment.yml, Makefile
data/README.md                  data source, files, download date, reconstruction steps
data/raw/MANIFEST.csv           URL, download time, size and SHA-256 of each file (data git-ignored)
src/run_phase1.py               one command that reproduces every Phase 1 output
src/nhanes_sleep_bp/
    config.py                   all analytic constants (cut points, codes, thresholds)
    download.py                 download + provenance manifest
    data.py                     load, merge (A1), recode, derived variables, flow (A4), quality checks
    wstats.py                   unweighted and survey-weighted statistics (A3)
    analysis.py                 every table (also saved as CSV)
    figures.py                  every figure (SVG + PNG)
    report.py                   Persian report: Jinja2 HTML, then PDF via headless Chrome
notebooks/phase1_walkthrough.ipynb   executed walkthrough of the main steps
figures/phase1/                 9 figures
reports/phase1.pdf              Phase 1 report (Persian)
reports/phase1/                 report HTML, template and tables/*.csv
tests/                          unit tests
```

## Key analytic decisions (details in the report)

| Decision | Choice | Reason |
|---|---|---|
| Blood pressure | mean of all available oscillometric readings (1–3) | NCHS method |
| Hypertension | SBP ≥ 130 or DBP ≥ 80 mmHg, or taking BP medication | 2017 ACC/AHA; NCHS Data Brief 511 |
| Habitual sleep | (5 × weekday + 2 × weekend) / 7 | uses both reported periods |
| Sleep categories | <7, 7 to <9, ≥9 h | AASM/SRS and NSF recommendations |
| `BPQ150` blank when `BPQ020` = No | coded "not on medication" | questionnaire skip pattern, not missing data |
| Codes 7/9/77/99 | set to missing | refused / don't know |
| Unusual but possible values | flagged, never deleted | no deletion without a stated rule |

## Data and license

NHANES public-use data are produced by CDC/NCHS and are in the public domain. The report font
(Vazirmatn) is distributed under the SIL Open Font License (`reports/assets/fonts/OFL.txt`).
