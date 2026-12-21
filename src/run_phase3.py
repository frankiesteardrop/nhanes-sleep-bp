"""Reproduce every Phase 3 output (sampling, estimation and statistical inference).

    python src/run_phase3.py            # tables, figures, HTML and reports/phase3.pdf
    python src/run_phase3.py --no-pdf   # skip the PDF step

The analytic sample is rebuilt from the raw files with the Phase 1 code, so all three
phases use exactly the same 5,736 adults. The six raw files are verified against the
SHA-256 values in data/raw/MANIFEST.csv (and downloaded only if they are missing).
"""
import argparse
import hashlib
import json
import warnings

import pandas as pd

from nhanes_sleep_bp import config, data, download, figures3, inference, report

warnings.filterwarnings("ignore", category=FutureWarning)

RAW_FILES = ["DEMO_L.xpt", "BPXO_L.xpt", "SLQ_L.xpt", "BPQ_L.xpt", "BMX_L.xpt", "SMQ_L.xpt"]


def verify_raw():
    """Download missing files, then check every raw file against the recorded SHA-256."""
    manifest_path = config.DATA_RAW / "MANIFEST.csv"
    original = manifest_path.read_bytes() if manifest_path.exists() else None
    if not all((config.DATA_RAW / f).exists() for f in RAW_FILES):
        download.download_all()
        if original is not None:                      # keep the provenance record of Phase 1 untouched
            manifest_path.write_bytes(original)
    manifest = pd.read_csv(manifest_path)
    manifest["name"] = manifest["file"].str.replace("\\", "/", regex=False).str.split("/").str[-1]
    for f in RAW_FILES:
        digest = hashlib.sha256((config.DATA_RAW / f).read_bytes()).hexdigest()
        expected = manifest.loc[manifest["name"] == f, "sha256"].iloc[0]
        status = "OK" if digest == expected else "MISMATCH"
        print(f"    {f:<11} sha256 {status}")
        if digest != expected:
            raise SystemExit(f"{f} differs from the file used in Phases 1-2; delete it and re-run.")


def main(make_pdf=True):
    print("1/4 Data (verified against the manifest)")
    verify_raw()
    raw = data.load_raw()
    merged, _ = data.merge_files(raw)
    a, _ = data.analytic_flow(data.derive_variables(merged))
    a = a.reset_index(drop=True)
    assert len(a) == 5736, "analytic sample differs from Phases 1-2"

    print(f"2/4 Inference on {len(a):,} adults (design-based; seed {config.RANDOM_SEED})")
    o = inference.run_all(a)
    key = {
        "n_analytic": len(a), "design_df": o["design"].df,
        "sbp_mean": o["est"].query("group == 'All adults' and outcome == 'sbp'")["estimate"].iloc[0],
        "htn_prev": o["est"].query("group == 'All adults' and outcome == 'htn'")["estimate"].iloc[0],
        "anova_p_classical": o["anova"]["p"], "anova_p_design_sbp": o["anova"]["wald"]["sbp"]["p"],
    }
    config.TABLE_DIR3.mkdir(parents=True, exist_ok=True)
    (config.TABLE_DIR3 / "key_numbers.json").write_text(json.dumps(key, indent=2, default=float))

    print("3/4 Figures")
    figures3.make_all(a, o)

    print("4/4 Report")
    html = report.render3(o, len(a))
    print(f"    HTML: {html.relative_to(config.ROOT)}")
    if make_pdf:
        pdf = report.to_pdf(html, config.PDF3_PATH)
        print(f"    PDF:  {pdf.relative_to(config.ROOT)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-pdf", action="store_true", help="skip HTML-to-PDF conversion")
    main(make_pdf=not p.parse_args().no_pdf)
