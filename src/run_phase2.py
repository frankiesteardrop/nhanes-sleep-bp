"""Reproduce every Phase 2 output (probability and distributions).

    python src/run_phase2.py            # tables, figures, HTML and reports/phase2.pdf
    python src/run_phase2.py --no-pdf   # skip the PDF step

The analytic sample is rebuilt from the raw files with the Phase 1 code, so
both phases always use exactly the same 5,736 adults.
"""
import argparse
import json
import warnings

from nhanes_sleep_bp import config, data, download, figures2, probability, report

warnings.filterwarnings("ignore", category=FutureWarning)


def main(make_pdf=True):
    print("1/4 Data (downloaded once, then cached)")
    download.download_all()
    raw = data.load_raw()
    merged, _ = data.merge_files(raw)
    a, _ = data.analytic_flow(data.derive_variables(merged))

    print(f"2/4 Probability analysis on {len(a):,} adults")
    o = probability.run_all(a)
    with open(config.TABLE_DIR2 / "key_numbers.json", "w") as f:
        json.dump({"n_analytic": len(a), **o["total_summary"], **{f"pp_{k}": float(v) for k, v in o["pp"].items()}},
                  f, indent=2)

    print("3/4 Figures")
    figures2.make_all(a, o)

    print("4/4 Report")
    html = report.render2(o, len(a))
    print(f"    HTML: {html.relative_to(config.ROOT)}")
    if make_pdf:
        pdf = report.to_pdf(html, config.PDF2_PATH)
        print(f"    PDF:  {pdf.relative_to(config.ROOT)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-pdf", action="store_true", help="skip HTML-to-PDF conversion")
    main(make_pdf=not p.parse_args().no_pdf)
