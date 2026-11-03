"""Reproduce every Phase 1 output from the public NHANES files.

    python src/run_phase1.py            # download (if needed), analyse, build PDF
    python src/run_phase1.py --no-pdf   # everything except the PDF step
"""
import argparse
import json
import warnings

from nhanes_sleep_bp import analysis, config, data, download, figures

warnings.filterwarnings("ignore", category=FutureWarning)


def main(make_pdf=True):
    print("1/5 Downloading NHANES files (cached after the first run)")
    download.download_all()

    print("2/5 Loading, merging and recoding")
    raw = data.load_raw()
    merged, merge_report = data.merge_files(raw)
    d = data.derive_variables(merged)
    a, flow = data.analytic_flow(d)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    a.to_csv(config.DATA_PROCESSED / "analytic_phase1.csv", index=False)
    analysis._save(merge_report, "t1_merge_report")
    analysis._save(flow, "t3_analytic_flow")
    quality = analysis._save(data.quality_checks(raw, merged, d, a), "t2_quality_checks")

    print("3/5 Descriptive tables")
    t = {
        "merge": merge_report, "flow": flow, "quality": quality,
        "missing": analysis.missingness(d), "freq": analysis.frequency_tables(a),
        "quant": analysis.quantitative_summary(a), "rvw": analysis.raw_vs_weighted(a),
        "wage": analysis.weights_by_age(a), "rr": analysis.response_rates(),
        "cmp": analysis.compare_by_sleep(a), "cmp_med": analysis.compare_by_sleep_med(a),
        "valid": analysis.validation(d),
    }
    extra = {
        "n_total": len(d), "n_analytic": len(a),
        "n_strata": int(a["strata"].nunique()), "n_psu": int(a[["strata", "psu"]].drop_duplicates().shape[0]),
        "sum_weights_millions": float(a["wt_mec"].sum() / 1e6),
        "kish_deff": analysis.ws.kish_deff(a["wt_mec"]),
        "wt_min": float(a["wt_mec"].min()), "wt_max": float(a["wt_mec"].max()),
        "whole_hour_share": float((a["sleep_wd"] % 1 == 0).mean() * 100),
        "n_weekday_gt_weekend": int((a["sleep_we"] > a["sleep_wd"]).sum()),
        "corr_sbp_sleep": float(a[["sbp", "sleep_avg"]].corr().iloc[0, 1]),
        "corr_sbp_age": float(a[["sbp", "age"]].corr().iloc[0, 1]),
    }
    t["extra"] = extra
    with open(config.TABLE_DIR / "key_numbers.json", "w") as f:
        json.dump(extra, f, indent=2)

    print("4/5 Figures")
    figures.fig_flow(flow)
    figures.fig_structure(merge_report)
    figures.fig_weights(a, t["rr"])
    figures.fig_sbp(a)
    figures.fig_sleep(a)
    figures.fig_weighted_vs_unweighted(t["freq"])
    figures.fig_sbp_by_sleep(a)
    figures.fig_htn_by_sleep_age(t["cmp"], a)
    figures.fig_missingness(t["missing"])

    print("5/5 Report")
    from nhanes_sleep_bp import report
    html = report.render(t)
    print(f"    HTML: {html.relative_to(config.ROOT)}")
    if make_pdf:
        pdf = report.to_pdf(html)
        print(f"    PDF:  {pdf.relative_to(config.ROOT)}")
    print(f"Done. Analytic sample: {len(a):,} adults.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-pdf", action="store_true", help="skip HTML-to-PDF conversion")
    main(make_pdf=not p.parse_args().no_pdf)
