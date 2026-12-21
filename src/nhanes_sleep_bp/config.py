"""Central configuration: paths, data sources and every analytic constant.

All analytic decisions that a reader may want to audit (cut points, special
codes, inclusion rules) live here so that they are defined exactly once.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_EXTERNAL = ROOT / "data" / "external"
DATA_PROCESSED = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures" / "phase1"
REPORT_DIR = ROOT / "reports"
PHASE1_DIR = REPORT_DIR / "phase1"
TABLE_DIR = PHASE1_DIR / "tables"
ASSET_DIR = REPORT_DIR / "assets"
PDF_PATH = REPORT_DIR / "phase1.pdf"
FIG_DIR2 = ROOT / "figures" / "phase2"
PHASE2_DIR = REPORT_DIR / "phase2"
TABLE_DIR2 = PHASE2_DIR / "tables"
PDF2_PATH = REPORT_DIR / "phase2.pdf"
FIG_DIR3 = ROOT / "figures" / "phase3"
PHASE3_DIR = REPORT_DIR / "phase3"
TABLE_DIR3 = PHASE3_DIR / "tables"
PDF3_PATH = REPORT_DIR / "phase3.pdf"

# --------------------------------------------------------------------------
# Data sources (NHANES August 2021 - August 2023, file suffix "_L")
# --------------------------------------------------------------------------
CYCLE_LABEL = "NHANES August 2021 - August 2023"
BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles"

# file -> (component, short description, eligible ages)
FILES = {
    "DEMO_L": ("Demographics", "Demographics, interview/exam status, sample weights, design variables", "all ages"),
    "BPXO_L": ("Examination (MEC)", "Blood pressure: three oscillometric readings", "8+ years"),
    "BMX_L": ("Examination (MEC)", "Body measures: weight, height, BMI, waist", "all ages"),
    "SLQ_L": ("Questionnaire (home/phone)", "Sleep: usual sleep/wake times and derived sleep hours", "16+ years"),
    "BPQ_L": ("Questionnaire (home/phone)", "Blood pressure & cholesterol: diagnosis and medication", "16+ years"),
    "SMQ_L": ("Questionnaire (home/phone)", "Cigarette smoking", "18+ years"),
}

RESPONSE_RATES_URL = (
    "https://wwwn.cdc.gov/nchs/data/ResponseRates/"
    "NHANES-August-2021-August-2023-Response-Rates.xlsx"
)

# Published NCHS estimates used to validate the pipeline (crude, weighted).
# Fryar CD et al. NCHS Data Brief No. 511 (2024); Emmerich SD et al. NCHS Data Brief No. 508 (2024).
NCHS_HTN = {"n": 6084, "total": 47.7, "men": 50.8, "women": 44.6,
            "18-39": 23.4, "40-59": 52.5, "60+": 71.6}
NCHS_OBESITY = {"n": 5929, "obesity": 40.3, "severe": 9.4, "men": 39.2, "women": 41.3}

# --------------------------------------------------------------------------
# Analytic constants
# --------------------------------------------------------------------------
MIN_AGE = 20                      # analytic population: adults aged 20+
AGE_TOPCODE = 80                  # RIDAGEYR = 80 means "80 years or older"
PIR_TOPCODE = 5.0                 # INDFMPIR = 5 means ">= 5"
SLEEP_BOTTOM_CODE = 2.0           # SLD012/SLD013 = 2 means "< 3 hours"
SLEEP_TOP_CODE = 14.0             # SLD012/SLD013 = 14 means ">= 14 hours"

# Habitual sleep categories (h/day): AASM/SRS consensus (>= 7 h) and NSF ranges
SLEEP_BINS = [0, 7, 9, 24]
SLEEP_LABELS = ["Short (<7 h)", "Recommended (7 to <9 h)", "Long (>=9 h)"]

AGE_BINS = [20, 40, 60, 200]
AGE_LABELS = ["20-39", "40-59", "60+"]

BMI_BINS = [0, 18.5, 25, 30, 200]
BMI_LABELS = ["Underweight (<18.5)", "Normal (18.5-24.9)", "Overweight (25-29.9)", "Obesity (>=30)"]

PIR_BINS = [0, 1.3, 3.5, 100]
PIR_LABELS = ["<1.30", "1.30-3.49", ">=3.50"]

# 2017 ACC/AHA thresholds (mmHg)
HTN_SBP, HTN_DBP = 130, 80

# Data-quality screening thresholds (flag only, never used to delete)
BMI_FLAG_LOW, BMI_FLAG_HIGH = 15, 70
BP_READING_DIFF_FLAG = 30         # |max - min| of SBP readings within a person

SEX_LABELS = {1: "Men", 2: "Women"}
RACE_LABELS = {
    1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
    4: "Non-Hispanic Black", 6: "Non-Hispanic Asian", 7: "Other/Multiracial",
}
EDUC_LABELS = {
    1: "Less than 9th grade", 2: "9-11th grade", 3: "High school/GED",
    4: "Some college/AA", 5: "College graduate+",
}
SMOKE_LABELS = ["Never", "Former", "Current"]

RANDOM_SEED = 1405

# Phase 3 settings
ALPHA = 0.05                      # significance level used for every test and (1 - alpha) intervals
N_BOOT = 4000                     # Rao-Wu bootstrap replicates
SIM_REPS = 5000                   # Monte Carlo samples per sample size (sampling-distribution demo)
SIM_SIZES = [25, 100, 400, 1600]
