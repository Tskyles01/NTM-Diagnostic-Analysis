"""
Ported from original script 02_ppd_diagnosis.py (same logic).
QUESTION
  How often is the PPD (tuberculin skin test) positive in children with microbiologically confirmed NTM,
  and how often do PPD and QuantiFERON-TB Gold disagree?
PATIENTS
  Eligible = all patients except "None of the above" (inclusion_criteria___10 = 1).
MICROBIOLOGICALLY CONFIRMED NTM
  "Positive NTM culture" inclusion criterion checked (inclusion_criteria___1 = 1)
  OR >= 1 positive NTM result in the free-text PCR field biop_pcr_results (any repeating instance).
  PCR text = positive if it names an NTM (mycobacter, MAC, avium, intracellulare, haemophilum, chelonae,
  abscessus, fortuitum, szulgai, atypical); negative if it starts with "No"/"Negative"; "Not reported" = no
  result; anything else = unclassified (listed in results/patient_level, never in this file).
PPD RESULT
  ppd: 1 = positive, 0 = negative, 9 = not obtained. Not obtained and blank are EXCLUDED (never counted negative).
SENSITIVITY = PPD positive / (PPD positive + negative) among confirmed NTM; exact (Clopper-Pearson) 95% CI.
PPD vs QUANTIFERON (paired testing) = patients with BOTH tests positive or negative.
  Discordant = PPD+/QFT- or PPD-/QFT+. Exact McNemar test; Cohen's kappa (normal-approximation CI).
  The abstract's "paired testing" figure uses ALL eligible patients with both tests.
"""
import matplotlib.pyplot as plt
import pandas as pd
from common import Report, two_by_two, agreement, heatmap_2x2, fmt
from tb_tests import build_dataset, analyze_test


def main():
    R = Report("02_ppd", "Does PPD detect NTM? PPD sensitivity and PPD vs QuantiFERON agreement",
               "fig1_ppd_sensitivity, fig2_ppd_result_by_confirmation_source, fig3_ppd_vs_quantiferon",
               "s02_ppd.py", __doc__)
    a, audit, n_rec, n_excl = build_dataset()
    res = analyze_test(R, a, audit, n_rec, n_excl, "ppd", "ppd_result", "PPD", "PPD",
                       "fig1_ppd_sensitivity.png", "fig2_ppd_result_by_confirmation_source.png")
    for k, v in res.items():
        R.key(f"ppd_{k}", v)

    R.section("PPD vs QUANTIFERON GOLD (paired positive/negative results only; fig3_ppd_vs_quantiferon)")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (label, tag, sub) in zip(axes, [("All analyzed patients", "all", a),
                                            ("Confirmed NTM only", "confirmed", a[a.confirmed_ntm == 1])]):
        pair = sub[sub.ppd_result.notna() & sub.qg_result.notna()]
        t = two_by_two(pair.ppd_result, pair.qg_result)
        r = agreement(t)
        R(f"\n{label}: paired n={r['n_pairs']}")
        R(pd.DataFrame(t, index=["PPD neg", "PPD pos"], columns=["QFT neg", "QFT pos"]).to_string())
        if r["n_pairs"]:
            R(f"  Discordant (either direction): {fmt(r['discordant_total'], r['n_pairs'])}")
            R(f"    PPD+/QFT- = {r['discordant_Apos_Bneg']};  PPD-/QFT+ = {r['discordant_Aneg_Bpos']}")
            R(f"  % agreement {100 * r['percent_agreement']:.1f}; exact McNemar p={r['mcnemar_exact_p']:.3g}")
            R(f"  Cohen kappa {r['cohen_kappa']:.3f} (95% CI {r['kappa_ci_low']:.3f} to {r['kappa_ci_high']:.3f})"
              if "cohen_kappa" in r else "  Cohen kappa: " + r["kappa_note"])
        R.key(f"paired_{tag}_n", r["n_pairs"]); R.key(f"paired_{tag}_discordant", r.get("discordant_total"))
        R.key(f"paired_{tag}_ppdpos_qftneg", r.get("discordant_Apos_Bneg"))
        R.key(f"paired_{tag}_ppdneg_qftpos", r.get("discordant_Aneg_Bpos"))
        R.key(f"paired_{tag}_mcnemar_p", r.get("mcnemar_exact_p")); R.key(f"paired_{tag}_kappa", r.get("cohen_kappa"))
        heatmap_2x2(ax, t, ["PPD neg", "PPD pos"], ["QFT neg", "QFT pos"], label)
    fig.suptitle("PPD vs QuantiFERON Gold (paired positive/negative results only)")
    R.save_fig(fig, "fig3_ppd_vs_quantiferon.png")
    R("\nSmall paired counts: interpret kappa and McNemar cautiously.")
    R.finish()


if __name__ == "__main__":
    main()
