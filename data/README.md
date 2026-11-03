# Data

No data files are stored in this repository. Everything is downloaded from the
official CDC/NCHS website by `src/nhanes_sleep_bp/download.py`, which runs
automatically as step 1 of `python src/run_phase1.py`.

## Source

National Health and Nutrition Examination Survey (NHANES), **August 2021 – August 2023**
(file suffix `_L`), National Center for Health Statistics, CDC. Public-use files; no
data-use agreement is required.

- Cycle page: https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2021-2023
- File pattern: `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/<FILE>.xpt`
- Response rates: https://wwwn.cdc.gov/nchs/nhanes/ResponseRates.aspx

## Files used

| File | Content | Rows | Used variables |
|---|---|---:|---|
| `DEMO_L` | Demographics, weights, design | 11,933 | `SEQN RIDSTATR RIAGENDR RIDAGEYR RIDRETH3 DMDEDUC2 RIDEXPRG INDFMPIR WTMEC2YR WTINT2YR SDMVSTRA SDMVPSU` |
| `BPXO_L` | Oscillometric blood pressure (3 readings) | 7,801 | `BPXOSY1-3 BPXODI1-3` |
| `SLQ_L` | Sleep and wake times, sleep hours | 8,501 | `SLQ300 SLQ310 SLD012 SLD013` |
| `BPQ_L` | Hypertension diagnosis and medication | 8,501 | `BPQ020 BPQ150` |
| `BMX_L` | Body measures | 8,860 | `BMXBMI BMXWAIST` |
| `SMQ_L` | Smoking | 9,015 | `SMQ020 SMQ040` |
| Response-rate table (xlsx) | Screened / interviewed / examined by age | – | used for Figure 2A |

The codebook page (`.htm`) of every file is saved next to the data in `data/raw/docs/`.

## Download date and integrity

Downloaded on **2026-11-01** (10 Aban 1405). `data/raw/MANIFEST.csv` (committed) lists the
URL, download time (UTC), size and SHA-256 of every file, so a later download can be
checked against the one used for the report. To re-download, delete `data/raw/MANIFEST.csv`.

## Re-creating the analytic dataset

1. `download.py` saves the `.xpt` files to `data/raw/`.
2. `data.load_raw()` reads them with `pandas.read_sas(format="xport")`.
3. `data.merge_files()` left-joins every file onto `DEMO_L` by `SEQN`. Uniqueness and one-to-one matching are asserted, and the result has 11,933 rows.
4. `data.derive_variables()` recodes refused / don't-know codes to missing and applies the skip patterns (`BPQ150`, `SMQ040`). It also builds the derived variables (mean BP, hypertension, habitual sleep, categories).
5. `data.analytic_flow()` applies the six inclusion criteria, giving **5,736 adults**.
6. The result is written to `data/processed/analytic_phase1.csv` (git-ignored).
