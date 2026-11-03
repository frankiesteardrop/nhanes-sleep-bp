"""Build and execute notebooks/phase1_walkthrough.ipynb (outputs are stored in the file)."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
cells = [
    md("# Phase 1 walkthrough: NHANES 2021–2023, sleep and blood pressure\n"
       "This notebook steps through the Phase 1 pipeline using the same functions as "
       "`src/run_phase1.py`, so every number matches `reports/phase1.pdf`. "
       "Run `python src/run_phase1.py` once first to download the data."),
    code("import sys, warnings\nsys.path.insert(0, '../src')\nwarnings.filterwarnings('ignore')\n"
         "import pandas as pd\npd.set_option('display.width', 160)\n"
         "from nhanes_sleep_bp import data, analysis, wstats"),
    md("## A1 — Files and merge on `SEQN`"),
    code("raw = data.load_raw()\nmerged, merge_report = data.merge_files(raw)\n"
         "merge_report[['file', 'rows', 'unique_seqn', 'matched_in_demo', 'rows_after_merge']]"),
    md("## Derived variables and A4 — analytic population"),
    code("d = data.derive_variables(merged)\na, flow = data.analytic_flow(d)\nflow"),
    md("## Task 5 — data-quality screening"),
    code("data.quality_checks(raw, merged, d, a)[['check', 'variable', 'count', 'denominator', 'decision']]"),
    md("## A2 — weights: each participant represents a different number of people"),
    code("analysis.weights_by_age(a).round(1)"),
    code("print('Sum of WTMEC2YR (millions):', round(a.wt_mec.sum() / 1e6, 1))\n"
         "print('Kish design effect from unequal weights:', round(wstats.kish_deff(a.wt_mec), 2))"),
    md("## A3 — unweighted vs weighted summaries"),
    code("analysis.raw_vs_weighted(a).round(2)"),
    md("### Validation against published NCHS estimates"),
    code("analysis.validation(d).round(2)"),
    md("## Tasks 6–7 — distributions, centre and spread"),
    code("analysis.quantitative_summary(a)[['variable', 'n', 'mean', 'sd', 'q1', 'median', 'q3', 'iqr', 'skewness', 'w_mean', 'w_median']].round(2)"),
    md("## Task 9 — descriptive comparison by sleep category (no inference)"),
    code("analysis.compare_by_sleep(a)[['age_stratum', 'sleep_cat', 'n', 'sbp_mean_w', 'htn_pct_w', 'age_mean_w', 'bmi_mean_w']].round(1)"),
    md("Figures are written to `figures/phase1/` by `src/run_phase1.py`; for example:"),
    code("from IPython.display import Image\nImage('../figures/phase1/fig07_sbp_by_sleep.png', width=800)"),
]
nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
nbformat.write(nb, HERE / "phase1_walkthrough.ipynb")
print("written", HERE / "phase1_walkthrough.ipynb")
