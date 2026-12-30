"""
Ported from original script 03_quant_gold.py (same logic).
QUESTION
  How often is QuantiFERON-TB Gold (QFT) positive in children with microbiologically confirmed NTM?
PATIENTS
  Eligible = all patients except "None of the above" (inclusion_criteria___10 = 1).
MICROBIOLOGICALLY CONFIRMED NTM
  "Positive NTM culture" inclusion criterion checked (inclusion_criteria___1 = 1)
  OR >= 1 positive NTM result in the free-text PCR field biop_pcr_results (same rule as 02_ppd).
QUANTIFERON RESULT
  quant_gold: 1 = positive, 0 = negative, 9 = not obtained. Not obtained and blank are EXCLUDED (never negative).
SENSITIVITY = QFT positive / (QFT positive + negative) among confirmed NTM; exact (Clopper-Pearson) 95% CI.
PPD vs QFT agreement is reported once, in 02_ppd/results.txt (the original fig3 here was the same table transposed).
"""
from common import Report
from tb_tests import build_dataset, analyze_test


def main():
    R = Report("03_quantiferon", "Does QuantiFERON-TB Gold detect NTM? QuantiFERON sensitivity",
               "fig1_quantiferon_sensitivity, fig2_quantiferon_result_by_confirmation_source",
               "s03_quantiferon.py", __doc__)
    a, audit, n_rec, n_excl = build_dataset()
    res = analyze_test(R, a, audit, n_rec, n_excl, "quant_gold", "qg_result", "QuantiFERON", "QuantiFERON-TB Gold",
                       "fig1_quantiferon_sensitivity.png", "fig2_quantiferon_result_by_confirmation_source.png")
    for k, v in res.items():
        R.key(f"qft_{k}", v)
    R("\nPPD vs QuantiFERON agreement: see results/02_ppd/results.txt")
    R.finish()


if __name__ == "__main__":
    main()
