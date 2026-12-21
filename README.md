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
| **2** | Probability and distributions | [`reports/phase2.pdf`](reports/phase2.pdf) | `phase-2` |
| **3** | Sampling, estimation and inference | [`reports/phase3.pdf`](reports/phase3.pdf) | `phase-3` |
| 4 | Regression, correlation, diagnostics | – | – |
| 5 | Robustness and final report | – | – |

### Phase 1 at a glance

- Six NHANES files merged one-to-one on `SEQN` (11,933 participants), giving an **analytic sample of 5,736 adults** after 6 documented inclusion steps.
- Survey weight: `WTMEC2YR` (exam weight, because exam BP is combined with interview sleep).
- **Pipeline validated:** the same code reproduces 8 published NCHS estimates (hypertension, NCHS Data Brief 511; obesity, Data Brief 508). Sample sizes match exactly, and every estimate is within 0.04 percentage points.
- Weighted hypertension prevalence is 49.0% (unweighted 55.2%). The gap comes from this cycle's age-based oversampling.
- The descriptive pattern is a small U-shape. Short sleepers average +1.8 mmHg and long sleepers +1.2 mmHg SBP versus 7–9 h sleepers (weighted), against an SD of 18 mmHg. No inferential claims are made in Phase 1.

### Phase 2 at a glance

- Events: hypertension (H), sleep categories (S/R/L), SBP ≥ 130 (T); random variables: SBP, weekday sleep, binomial count K.
- P(H) = 0.490 in the population (0.552 in the sample). P(H | short) = 0.539, P(H | recommended) = 0.467 and P(H | long) = 0.514, so H and sleep are close to, but not exactly, independent, and the dependence differs by age.
- Law of total probability: the sample's age mix alone explains about 87% of the weighted-vs-unweighted gap (A4).
- Binomial model (A2): counts in random subsamples of 20 match Binomial(20, 0.298) (variance ratio 1.00). Subsamples from one PSU are slightly over-dispersed (1.07), and subsamples from one age group strongly so (2.85, non-constant p).
- SBP is right-skewed (skewness 0.91). The normal model fits the centre but underestimates P(SBP ≥ 180) about 11-fold, and log SBP is close to normal (A3).
- Expected value and variance, covariance (including Var(SBP − DBP) = Var + Var − 2 Cov), and Bayes' theorem P(S | H).

### Phase 3 at a glance

- **Design-based inference.** Weights (`WTMEC2YR`), 15 strata and 30 PSUs are used for every estimate: Taylor linearization for standard errors, t critical values with 15 df (PSUs − strata), subpopulations analysed inside the full design. The implementation (`survey.py`) is checked against textbook cases with closed-form variances and against two independent methods (delete-one-PSU jackknife, Rao–Wu bootstrap): standard errors agree within 0.12% / 1.4%.
- Population estimates: mean SBP 121.3 mmHg (95% CI 120.5–122.1) and hypertension prevalence 49.0% (46.7–51.2). Design effect ≈ 2.6–2.7, i.e. an effective sample size of about 2,100 instead of 5,736.
- **Planned tests (short vs recommended sleep, two-sided, α = 0.05):** SBP +1.83 mmHg (95% CI 0.04 to 3.62, p = 0.045, Cohen d = 0.11) and hypertension +7.2 percentage points (1.6 to 12.9, p = 0.016; PR 1.15, OR 1.34). Long vs recommended: no evidence of a difference (exploratory).
- **Classical vs design-based:** the textbook ANOVA gives p < 0.001 (η² = 0.4%), the design-based Wald test gives p = 0.084 for SBP (p = 0.035 for hypertension). Ignoring weights and PSUs makes the evidence look much stronger than it is.
- Sampling distribution by Monte Carlo (SD of the mean matches σ/√n; CLT), ANOVA assumption checks (Levene, Welch, log, Kruskal–Wallis, Tukey vs Holm contrasts), PSU-level Rao–Wu bootstrap for the prevalence ratio, odds ratio, Cohen d and medians (medians are unstable and not used for inference), paired-vs-independent demonstration, and exploratory stratified comparisons (medication use, age).

## Reproduce

Requires Python ≥ 3.11 and, for the PDF step, Google Chrome / Chromium / Edge.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run_phase1.py          # downloads data (~6 MB), builds Phase 1 tables, figures, HTML and PDF
python src/run_phase2.py          # Phase 2: probability and distributions -> reports/phase2.pdf
python src/run_phase3.py          # Phase 3: sampling, estimation, inference -> reports/phase3.pdf
python -m pytest -q tests         # 28 unit tests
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
src/run_phase2.py               one command that reproduces every Phase 2 output
src/run_phase3.py               one command that reproduces every Phase 3 output (verifies raw-file checksums first)
src/nhanes_sleep_bp/
    config.py                   all analytic constants (cut points, codes, thresholds)
    download.py                 download + provenance manifest
    data.py                     load, merge (A1), recode, derived variables, flow (A4), quality checks
    wstats.py                   unweighted and survey-weighted statistics (A3)
    analysis.py                 every table (also saved as CSV)
    figures.py                  every figure (SVG + PNG)
    probability.py              Phase 2: events, joint/conditional probability, binomial, normal, E/Var, covariance, Bayes
    figures2.py                 Phase 2 figures
    survey.py                   Phase 3: design-based estimation (Taylor, jackknife, Rao-Wu bootstrap, Wald, KG intervals)
    inference.py                Phase 3: sampling distributions, CIs, tests, ANOVA, bootstrap, subgroups
    figures3.py                 Phase 3 figures
    report.py                   Persian reports: Jinja2 HTML, then PDF via headless Chrome
notebooks/phase1_walkthrough.ipynb   executed walkthrough of the main steps
figures/phase1/, phase2/, phase3/  9 + 7 + 10 figures (SVG + PNG)
reports/phase1.pdf, phase2.pdf, phase3.pdf  phase reports (Persian)
reports/phase1/, phase2/, phase3/  report HTML, template and tables/*.csv
reports/assets/                 shared stylesheet and font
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
