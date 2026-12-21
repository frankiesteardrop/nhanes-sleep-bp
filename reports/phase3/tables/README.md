# Phase 3 tables (CSV)

Every table of `reports/phase3.pdf` that contains numbers is saved here by `python src/run_phase3.py`.
Report table numbers and CSV names follow different numbering, so this index maps one to the other.

| Report table | File | Content |
|---|---|---|
| 4 | `t12_variance_validation.csv` | Taylor vs delete-one-PSU jackknife vs Rao-Wu bootstrap standard errors |
| 5 | `t3_sampling_distribution.csv` | Monte-Carlo sampling distribution of the mean and proportion |
| 6, 7 | `t2_population_estimates.csv` | Design-based estimates, CIs (Taylor, logit, Korn-Graubard), DEFF, classical version |
| 8, 9, 15 | `t5_two_group_comparisons.csv` | Short/Recommended/Long contrasts: difference, SE, CI, t, p, Holm, effect sizes (Cohen d/h, PR, OR), classical Welch/z |
| 10 | `t10_hypothesis_tests_T1_T7.csv` | Summary of the pre-specified tests T1-T7 (estimate, CI, statistic, p, Holm, effect size, decision) |
| 12 (and effect sizes below it) | `t11_anova_overall_tests.csv` | Classical, Welch, log, Kruskal-Wallis, Levene, design-based Wald; eta2, omega2, weighted R2 |
| 13 | `t13_pairwise_tukey_vs_design_holm.csv` | Where the difference is: Tukey vs design-based contrasts with Holm |
| 14 | `t8_bootstrap_vs_standard.csv` | Standard vs bootstrap (percentile and SE x t) vs jackknife intervals |
| 16 | `t9_subgroup_comparisons.csv` | Exploratory stratified comparisons (medication, age), unadjusted |
| section 5 (T7) | `t14_paired_example.csv` | Weekend minus weekday sleep: paired analysis vs wrong independent analysis |
| - | `key_numbers.json` | Headline numbers used by the report text |

Tables 1, 2, 3 and 11 of the report are descriptive/text tables (no CSV).

Notes on columns: `p_holm` is the Holm adjustment over the three pairwise contrasts of one outcome (within the stratum for
`t9`); `p_holm_primary` (only in `t5`, whole sample) is the Holm adjustment over the two planned tests T1 and T2.
