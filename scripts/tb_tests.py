"""
Shared logic for the two tuberculosis screening tests (PPD and QuantiFERON-TB Gold).
Ported from original scripts 02_ppd_diagnosis.py and 03_quant_gold.py, which were identical except for
the test analysed. Used by s02_ppd.py and s03_quantiferon.py.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact
from common import (load_raw_text, require, eligible_patients, ntm_confirmation, num, cp_ci, fmt,
                    POS, NEG, NOT_OBTAINED)

NEEDED = ["record_id", "redcap_repeat_instrument", "inclusion_criteria___1", "inclusion_criteria___10",
          "ppd", "quant_gold", "biop_pcr_results"]
SOURCES = ["Culture only", "PCR only", "Culture + PCR"]
ORDER = ["Culture + PCR", "Culture only", "PCR only", "Neither"]
G_LAB, G_CLIN = "Lab-confirmed (culture and/or PCR)", "Clinical / other (no culture, no PCR)"


def build_dataset():
    """One row per eligible patient with confirmation source and PPD / QuantiFERON results."""
    raw = load_raw_text()
    require(raw, NEEDED)
    base, n_rec, n_excl = eligible_patients(raw)
    a, audit = ntm_confirmation(raw, base)                       # all repeating instances (as original)
    a["ppd"] = num(base["ppd"]).values
    a["quant_gold"] = num(base["quant_gold"]).values
    a["ppd_result"] = a.ppd.where(a.ppd.isin([NEG, POS]))       # 9 / blank -> missing, NOT negative
    a["qg_result"] = a.quant_gold.where(a.quant_gold.isin([NEG, POS]))
    a["group"] = np.where(a.confirmed_ntm == 1, G_LAB, G_CLIN)
    return a, audit, n_rec, n_excl


def analyze_test(R, a, audit, n_rec, n_excl, raw_col, res_col, short, long_name, fig1, fig2):
    """Cohort flow, sensitivity, sensitivity by confirmation source, exploratory specificity,
    positivity among all NTM, and figures 1-2 for one test. Returns a dict of headline numbers."""
    confirmed = a.confirmed_ntm == 1
    flow = [("Patients in export (one row each)", n_rec),
            ('Excluded: "None of the above" inclusion criterion', n_excl),
            ("Patients analyzed (eligible)", len(a)),
            ("  Confirmed NTM (culture criterion OR positive PCR)", int(confirmed.sum())),
            ("    Culture criterion only", int((a.source == "Culture only").sum())),
            ("    PCR only (culture criterion not checked)", int((a.source == "PCR only").sum())),
            ("    Culture + PCR", int((a.source == "Culture + PCR").sum())),
            (f"  Confirmed NTM with {short} positive/negative", int((confirmed & a[res_col].notna()).sum())),
            (f"  Confirmed NTM with {short} not obtained / blank", int((confirmed & a[res_col].isna()).sum()))]
    R.section("COHORT FLOW")
    R.table(pd.DataFrame(flow, columns=["Step", "n"]))

    # ---- sensitivity
    c = a[confirmed & a[res_col].notna()]
    n, k = len(c), int((c[res_col] == POS).sum())
    lo, hi = cp_ci(k, n)
    R.section(f"SENSITIVITY OF {short.upper()} AMONG MICROBIOLOGICALLY CONFIRMED NTM ({fig1})")
    R(f"{short} positive among confirmed NTM with a {short} result: {fmt(k, n)}")
    rows = []
    for s in SOURCES:
        sub = c[c.source == s]
        if len(sub):
            kk = int((sub[res_col] == POS).sum())
            l_, h_ = cp_ci(kk, len(sub))
            rows.append(dict(source=s, n=len(sub), positive=kk, sensitivity_pct=round(100 * kk / len(sub), 1),
                             ci_low=round(l_, 1), ci_high=round(h_, 1)))
    R("\nBy how NTM was confirmed:")
    R.table(pd.DataFrame(rows))

    # ---- exploratory specificity
    R.section("EXPLORATORY: 'SPECIFICITY' / PPV / NPV (comparison group is NOT proven NTM-negative)")
    ctrl = a[(~confirmed) & a[res_col].notna()]
    if len(ctrl):
        tn, fp = int((ctrl[res_col] == NEG).sum()), int((ctrl[res_col] == POS).sum())
        tp, fn = k, n - k
        R(f"TP={tp} FN={fn} FP={fp} TN={tn}")
        R(f"Specificity {fmt(tn, tn + fp)}")
        R(f"PPV {100 * tp / (tp + fp):.1f}%" if tp + fp else "PPV not estimable")
        R(f"NPV {100 * tn / (tn + fn):.1f}%" if tn + fn else "NPV not estimable")
        R("CAUTION: comparison group = eligible patients NOT culture/PCR-confirmed. They met other inclusion")
        R("criteria (most probably have NTM), so these values are not true specificity. Do not report as such.")
    else:
        R(f"No non-confirmed patients with a {short} result: specificity, PPV and NPV not estimable.")

    # ---- positivity among ALL eligible NTM patients (incl. clinically diagnosed); text only
    R.section(f"{short.upper()} POSITIVITY AMONG ALL ELIGIBLE NTM PATIENTS (incl. clinically diagnosed; text only)")
    status = np.select([a[raw_col] == POS, a[raw_col] == NEG, a[raw_col] == NOT_OBTAINED],
                       ["positive", "negative", "not obtained"], default="blank")
    st_rows = []
    for name, mask in [("All eligible NTM", np.ones(len(a), bool)), (G_LAB, (a.group == G_LAB).to_numpy()),
                       (G_CLIN, (a.group == G_CLIN).to_numpy())]:
        v = a.loc[mask, res_col].dropna()
        kk = int((v == POS).sum())
        R(f"{name}: {short} positive {fmt(kk, len(v))}; tested pos/neg {len(v)} of {int(mask.sum())}")
        st_rows.append({"Group": name, **{s: int((status[mask] == s).sum())
                                          for s in ["positive", "negative", "not obtained", "blank"]}})
    L = a[(a.group == G_LAB) & a[res_col].notna()]
    C = a[(a.group == G_CLIN) & a[res_col].notna()]
    if len(L) and len(C):
        p = fisher_exact([[int((L[res_col] == POS).sum()), int((L[res_col] == NEG).sum())],
                          [int((C[res_col] == POS).sum()), int((C[res_col] == NEG).sum())]])[1]
        R(f"Lab-confirmed vs clinical/other positivity: Fisher exact p={p:.3g}")
    R(f"\n{short} status (not obtained and blank are NOT counted as negative):")
    R.table(pd.DataFrame(st_rows))

    # ---- PCR audit (free text stays in patient_level CSV, never in the .txt)
    R.patient_csv(audit, "pcr_text_classification_audit")
    n_uncl = int(audit.pcr_class.eq("unclassified").sum())
    R(f"\nPCR free-text entries classified: {len(audit)} (unclassified: {n_uncl}). "
      "Review them in results/patient_level/ (not uploaded).")

    # ---- Figure 1: sensitivity
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    p_ = 100 * k / n if n else 0
    ax.bar([f"{short} positive"], [p_], color="#2b6cb0", width=0.4)
    if n:
        ax.errorbar([0], [p_], yerr=[[p_ - lo], [hi - p_]], color="black", capsize=8)
    ax.set_ylim(0, 100); ax.set_ylabel("% of confirmed NTM"); ax.set_xlim(-0.8, 0.8)
    ax.set_title(f"{short} sensitivity: {k}/{n} = {p_:.1f}%\n(exact 95% CI {lo:.1f}-{hi:.1f}%)")
    R.save_fig(fig, fig1)

    # ---- Figure 2: result by confirmation source
    dist = (a[a[res_col].notna()].assign(R_=lambda x: x[res_col].map({POS: "positive", NEG: "negative"}))
            .groupby(["source", "R_"]).size().unstack(fill_value=0)
            .reindex(index=ORDER, columns=["negative", "positive"], fill_value=0))
    R(f"\n{short} result by NTM confirmation source (counts shown in {fig2}):")
    R.table(dist.reset_index().rename(columns={"source": "Confirmation source"}))
    R.table_csv(dist.reset_index(), f"{short.lower()}_result_by_source")
    fig, ax = plt.subplots(figsize=(8, 4))
    left = np.zeros(len(dist))
    for col, colr in [("negative", "#a0aec0"), ("positive", "#c05621")]:
        bars = ax.barh(dist.index, dist[col].values, left=left, color=colr, label=col)
        for rect, v, l_ in zip(bars, dist[col].values, left):
            if v > 0:
                ax.text(l_ + v / 2, rect.get_y() + rect.get_height() / 2, str(v), ha="center", va="center", fontsize=10)
        left += dist[col].values
    ax.invert_yaxis()
    ax.set_xlabel(f"Patients with {short} result"); ax.set_title(f"{short} result by NTM confirmation source")
    ax.legend(title=short, loc="lower right")
    R.save_fig(fig, fig2)
    return dict(sens_k=k, sens_n=n, sens_pct=100 * k / n if n else None, sens_ci_low=lo, sens_ci_high=hi,
                n_confirmed=int(confirmed.sum()), n_analyzed=len(a))
