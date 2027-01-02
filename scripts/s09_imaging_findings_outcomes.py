r"""
EVERY ULTRASOUND AND CT FINDING vs DISEASE DURATION, COMPLICATIONS AND TREATMENT SUCCESS
PATIENTS
  Eligible = all patients except "None of the above" (inclusion_criteria___10 = 1). Same rule as every script.
FINDINGS (patient level)
  US findings im_us___1-7 (im_type 1); CT findings im_ct___1-7 (im_type 2).
  A patient HAS a finding if ANY study of that modality shows it.
  A patient is EVALUABLE for a modality only if >= 1 study of that modality has >= 1 finding box checked
  ("findings recorded"). Patients whose studies have no boxes checked are excluded, because an unchecked box
  means "not reported", not a confirmed absence. Comparison group = evaluable patients without the finding.
OUTCOMES (same definitions as 06_delay_to_specialist; all require followup = 1)
  Disease duration = time_res: months from presentation to last known disease identification (as entered).
  Any complication = any comp___1-5 checked (missing if all comp boxes blank).
  Fistula complication = comp___2 (secondary).
TREATMENT SUCCESS (txfail on each intervention instance: 0 = success, 1 = failure; blank = unknown, excluded)
  Intervention groups (int_type / int_inexc_type):
    All interventions combined = every intervention instance of any type (observation, antibiotics, procedures).
    Complete excision = int_type 4.
    NTM-directed antibiotics = int_type 2 whose regimen (int_abx_regimen) names >= 1 NTM-active drug:
      clarithromycin, azithromycin, rifampin/rifampicin, rifabutin, ethambutol, amikacin, clofazimine,
      moxifloxacin. Courses with only other antibiotics (e.g. cephalexin, amoxicillin, clindamycin) or no
      regimen text are excluded from this group. Isoniazid (anti-TB) is not counted as NTM-directed.
    I&D or curettage = int_type 3 with int_inexc_type 1 (I&D) or 2 (incision and curettage); each is also
      reported separately in the text tables.
  Patient-level success for a group = every instance of that group with a known txfail has txfail = 0;
  failure = any instance of that group failed. Patients with no instance of that group (or all blank) are
  excluded from that comparison. Does not require followup = 1 (txfail is recorded per intervention).
  Reported as % SUCCESS with vs without each finding; OR > 1 = finding associated with higher success.
TESTS (identical in every table and figure; test functions in common.py; unadjusted, exploratory)
  Duration: median (IQR) with vs without the finding, difference in medians; two-sided Mann-Whitney U.
  Binary outcomes: % with vs without; Fisher exact test; conditional maximum-likelihood odds ratio with
  exact 95% CI (same conditional model as the Fisher test; near p = 0.05 the CI can still include 1
  because Fisher's two-sided p is not the inverse of a central CI).
  Testable = both groups non-empty and (binary outcomes) the outcome both occurs and does not occur.
  Untestable comparisons get p = NA and are not counted in the correction.
  Multiple testing: Benjamini-Hochberg false discovery rate (FDR) WITHIN EACH OUTCOME (family = the 14 US + CT
  findings tested against that one outcome). Families are never pooled across outcomes or across scripts.
  BH q < 0.05 = significant after FDR correction (expected share of false positives among these <= 5%).
FIGURES
  fig1_findings_vs_duration: median duration (IQR) with vs without each finding (US left, CT right).
  fig2_findings_vs_complications: % with any complication with vs without each finding (US left, CT right).
  fig3_findings_vs_fistula: same for fistula complication.
  fig4-fig7: % treatment success with vs without each finding for all interventions combined (fig4),
  complete excision (fig5), NTM-directed antibiotics (fig6), and I&D or curettage (fig7).
  Every bar label: n with/without; effect size (OR with exact 95% CI, or difference in medians); p; BH q.
"""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.multitest import multipletests
from common import (Report, load_raw, require, eligible_patients, num, miqr_txt, fnum, ptxt, p_label, or_txt,
                    compare_binary, compare_continuous, format_stats_table)

US = {"im_us___1": "Heterogeneously echoic nodes", "im_us___2": "Central necrosis", "im_us___3": "Loss of nodal architecture",
      "im_us___4": "Extranodal eruption", "im_us___5": "Skin/dermis involvement",
      "im_us___6": "Parotid/submandibular gland involvement", "im_us___7": "Calcifications"}
CT = {"im_ct___1": "Fat stranding", "im_ct___2": "Asymmetric adenopathy", "im_ct___3": "Low-density ring enhancement",
      "im_ct___4": "Necrotic foci", "im_ct___5": "Skin involvement", "im_ct___6": "Subcutaneous tissue involvement",
      "im_ct___7": "Parotid/submandibular gland involvement"}
MODS = [("Ultrasound", 1, US), ("CT", 2, CT)]
NTM_ABX = re.compile(r"clarithro|clarithromcyin|biaxin|azithro|zithromax|rifamp|rifabutin|ethambutol|amikacin|"
                     r"clofazimine|moxiflox", re.I)
SUCCESS = [("succ_all", "Success: all interventions", "fig4_findings_vs_success_all.png"),
           ("succ_cx", "Success: complete excision", "fig5_findings_vs_success_complete_excision.png"),
           ("succ_abx", "Success: NTM-directed antibiotics", "fig6_findings_vs_success_ntm_antibiotics.png"),
           ("succ_idc", "Success: I&D or curettage", "fig7_findings_vs_success_id_curettage.png"),
           ("succ_id", "Success: I&D only", None),
           ("succ_cur", "Success: curettage only", None)]
BINARY = [("any_comp", "Any complication", "fig2_findings_vs_complications.png"),
          ("fistula", "Fistula complication", "fig3_findings_vs_fistula.png")] + SUCCESS
METHODS_FOOTER = ("Binary outcomes: Fisher exact test; OR = conditional MLE with exact 95% CI. "
                  "Continuous outcomes: Mann-Whitney U (medians). Benjamini-Hochberg q (false discovery rate) "
                  "within each outcome; unadjusted, exploratory.")


def patient_findings(im, code, boxes):
    """Patient x finding (bool) for evaluable patients of one modality."""
    s = im[num(im.im_type).eq(code)]
    flags = s[list(boxes)].apply(pd.to_numeric, errors="coerce").eq(1)
    rec = flags.any(axis=1)
    pf = flags[rec].groupby(s.loc[rec, "record_id"]).any()
    return pf.rename(columns=boxes), int(len(s)), int(rec.sum())


def add_bh(df, family_cols, pcol="p"):
    """Benjamini-Hochberg q within each family (rows sharing family_cols). Adds 'BH q' and 'Tests in family'
    (number of testable comparisons the correction was applied to)."""
    df = df.copy()
    df["BH q"] = np.nan
    df["Tests in family"] = 0
    fam = [family_cols] if isinstance(family_cols, str) else list(family_cols)
    for _, idx in df.groupby(fam, sort=False).groups.items():
        sub = df.loc[idx, pcol]
        ok = sub.notna()
        if ok.any():
            df.loc[sub[ok].index, "BH q"] = multipletests(sub[ok].astype(float), method="fdr_bh")[1]
        df.loc[idx, "Tests in family"] = int(ok.sum())
    return df


def show_table(df):
    """Readable table for results.txt with p, BH q and family size as the last columns."""
    s = format_stats_table(df.drop(columns=["Outcome"]))
    s["BH q"] = df["BH q"].map(ptxt).values
    last = ["p", "BH q", "Tests in family"]
    return s[[c for c in s.columns if c not in last] + last]


def annotation(r):
    """Same label on every bar: n with/without; effect size; p; BH q."""
    parts = [f"n={int(r['With: n'])}/{int(r['Without: n'])}"]
    parts.append(or_txt(r) if r["Test"] == "Fisher exact" else f"diff {fnum(r['Difference in medians'])}")
    parts += [p_label(r["p"]), p_label(r["BH q"], "q")]
    return "; ".join(parts)


def main():
    R = Report("09_imaging_findings_outcomes", "Every US and CT finding vs disease duration, complications and treatment success",
               "fig1_findings_vs_duration, fig2_findings_vs_complications, fig3_findings_vs_fistula, "
               "fig4-fig7 findings vs treatment success",
               "s09_imaging_findings_outcomes.py", __doc__)
    d = load_raw()
    require(d, ["record_id", "redcap_repeat_instrument", "inclusion_criteria___10", "im_type", "followup",
                "time_res", "int_type", "int_inexc_type", "int_abx_regimen", "txfail"] + list(US) + list(CT) + [f"comp___{i}" for i in range(1, 6)])
    base, n_rec, n_excl = eligible_patients(d)
    base = base.set_index("record_id")
    im = d[d.redcap_repeat_instrument.eq("imaging") & d.record_id.isin(base.index)]

    follow = num(base.followup).eq(1)
    comp = base[[f"comp___{i}" for i in range(1, 6)]].apply(num)
    out = pd.DataFrame(index=base.index)
    out["duration"] = num(base.time_res).where(follow)
    out["any_comp"] = comp.eq(1).any(axis=1).astype(float).where(follow & comp.notna().any(axis=1))
    out["fistula"] = num(base.comp___2).where(follow)
    out["fistula"] = out.fistula.where(out.fistula.isin([0, 1]) | out.fistula.isna(), np.nan)

    # ---- treatment success per intervention group (patient level)
    iv = d[d.redcap_repeat_instrument.eq("interventionsmanagement") & d.record_id.isin(base.index)].copy()
    iv["it"], iv["sub"], iv["fail"] = num(iv.int_type), num(iv.int_inexc_type), num(iv.txfail)
    iv["ntm_abx"] = iv.it.eq(2) & iv.int_abx_regimen.fillna("").str.contains(NTM_ABX)
    groups = {"succ_all": pd.Series(True, index=iv.index), "succ_cx": iv.it.eq(4), "succ_abx": iv.ntm_abx,
              "succ_idc": iv.it.eq(3) & iv["sub"].isin([1, 2]), "succ_id": iv.it.eq(3) & iv["sub"].eq(1),
              "succ_cur": iv.it.eq(3) & iv["sub"].eq(2)}
    inst_rows = []
    for key, mask in groups.items():
        g = iv[mask & iv.fail.isin([0, 1])]
        out[key] = g.groupby("record_id").fail.max().map({0: 1.0, 1: 0.0}).reindex(out.index)
        lab = next(l for k, l, _ in SUCCESS if k == key)
        inst_rows.append({"Group": lab.replace("Success: ", ""), "Instances (known txfail)": len(g),
                          "Instances successful": int(g.fail.eq(0).sum()),
                          "Instance success %": 100 * g.fail.eq(0).mean() if len(g) else np.nan,
                          "Patients": int(out[key].notna().sum()), "Patients all successful": int(out[key].eq(1).sum()),
                          "Patient success %": 100 * out[key].eq(1).sum() / out[key].notna().sum()
                          if out[key].notna().any() else np.nan,
                          "Instances blank txfail": int((mask & iv.fail.isna()).sum())})
    n_abx = int(iv.it.eq(2).sum()); n_ntm = int(iv.ntm_abx.sum())

    R.section("COHORT")
    R(f"Eligible patients: {len(base)}; with follow-up (followup = 1): {int(follow.sum())}")
    R(f"Disease duration available: {int(out.duration.notna().sum())}; complication status available: "
      f"{int(out.any_comp.notna().sum())}")
    R(f"Disease duration, all patients with follow-up: {miqr_txt(out.duration)} months")
    R(f"\nAntibiotic courses (int_type 2): {n_abx}; NTM-directed by regimen text: {n_ntm}; "
      f"other/no regimen text (excluded from the NTM-antibiotic group): {n_abx - n_ntm}")
    R("\nTreatment success by intervention group (all eligible patients, before imaging restrictions):")
    st = pd.DataFrame(inst_rows)
    R.table(st.round(1)); R.table_csv(st, "treatment_success_by_group")

    dur_rows, bin_rows = [], []
    for mod, code, boxes in MODS:
        pf, n_studies, n_rec_studies = patient_findings(im, code, boxes)
        R(f"\n{mod}: {n_studies} studies, {n_rec_studies} with findings recorded; evaluable patients: {len(pf)}")
        for f in pf.columns:
            has = pf[f]
            dd = out.loc[pf.index, "duration"]
            dur_rows.append({"Outcome": "Disease duration (months)", "Modality": mod, "Finding": f,
                             **compare_continuous(dd[has], dd[~has])})
            for oc, olab, _ in BINARY:
                o = out.loc[pf.index, oc]
                keep = o.notna()
                bin_rows.append({"Outcome": olab, "Modality": mod, "Finding": f,
                                 **compare_binary(has[keep], o[keep].eq(1))})

    # Benjamini-Hochberg FDR within each outcome (family = 14 findings for that outcome)
    dur = add_bh(pd.DataFrame(dur_rows), "Outcome")
    cmp_ = add_bh(pd.DataFrame(bin_rows), "Outcome")

    R.section("DISEASE DURATION (months) WITH vs WITHOUT EACH FINDING (fig1); "
              f"BH family = this outcome ({int(dur['Tests in family'].iloc[0])} tests)")
    R.table(show_table(dur))
    R.table_csv(dur, "findings_vs_duration")

    figmap = {"Any complication": "fig2", "Fistula complication": "fig3",
              **{l: (fn.split("_")[0] if fn else "text only") for _, l, fn in SUCCESS}}
    for _, olab, _ in BINARY:
        s = cmp_[cmp_.Outcome == olab]
        k = int(s["Tests in family"].iloc[0])
        extra = "; OR > 1 = more success" if olab.startswith("Success") else ""
        R.section(f"{olab.upper()} WITH vs WITHOUT EACH FINDING ({figmap[olab]}); BH family = this outcome "
                  f"({k} tests){extra}")
        R.table(show_table(s))
    R.table_csv(cmp_, "findings_vs_binary_outcomes")

    R.section("SUMMARY: COMPARISONS WITH UNADJUSTED p < 0.05 (BH q = FDR-adjusted within that outcome)")
    any_row = False
    for _, r in dur[dur["p"] < .05].iterrows():
        any_row = True
        R(f"Duration - {r.Modality} {r.Finding}: median {fnum(r['With: median'])} vs {fnum(r['Without: median'])} "
          f"months; {p_label(r['p'])}; {p_label(r['BH q'], 'q')}")
    for _, r in cmp_[cmp_["p"] < .05].iterrows():
        any_row = True
        R(f"{r.Outcome} - {r.Modality} {r.Finding}: {r['With: %']:.1f}% vs {r['Without: %']:.1f}%; "
          f"{or_txt(r)}; {p_label(r['p'])}; {p_label(r['BH q'], 'q')}")
    if not any_row:
        R("None.")
    n_q = int((dur["BH q"] < .05).sum() + (cmp_["BH q"] < .05).sum())
    R(f"\nComparisons significant after Benjamini-Hochberg FDR correction (q < 0.05): {n_q}")
    R("\nAll comparisons are unadjusted for confounders and exploratory. A finding 'absent' means not reported on")
    R("any study with findings recorded. Duration reflects time to last known disease, which also depends on")
    R("follow-up length.")

    # ------------------------------------------------------------------ figures (one layout for all)
    def fig_pair(df, ycol_with, ycol_without, err, title, xlabel, fname, xmax=None):
        fig, axes = plt.subplots(1, 2, figsize=(18, 5.8))
        k = int(df["Tests in family"].iloc[0])
        for ax, (mod, _, _) in zip(axes, MODS):
            s = df[df.Modality == mod].reset_index(drop=True)
            y = np.arange(len(s)); h = .38
            ax.barh(y - h / 2, s[ycol_with], h, color="#c05621", label="Finding present")
            ax.barh(y + h / 2, s[ycol_without], h, color="#a0aec0", label="Not reported")
            if err:
                for col, off, q1, q3 in [(ycol_with, -h / 2, "With: Q1", "With: Q3"),
                                         (ycol_without, h / 2, "Without: Q1", "Without: Q3")]:
                    ax.errorbar(s[col], y + off, xerr=[(s[col] - s[q1]).clip(lower=0), (s[q3] - s[col]).clip(lower=0)],
                                fmt="none", ecolor="#303030", capsize=2, lw=.8)
                top = s["With: Q3"].combine(s["Without: Q3"], max).fillna(0)
            else:
                top = s[ycol_with].combine(s[ycol_without], max).fillna(0)
            scale = xmax or (float(np.nanmax(top)) if len(top) else 1) or 1
            for i, r in s.iterrows():
                ax.text(top[i] + scale * .02, i, annotation(r), va="center", fontsize=6.5)
            ax.set_yticks(y, s.Finding, fontsize=8); ax.invert_yaxis()
            ax.set_xlim(0, scale * 1.9)
            ticks = [t for t in ax.get_xticks() if 0 <= t <= scale * 1.001]
            ax.set_xticks(ticks)
            ax.set_xlabel(xlabel); ax.set_title(mod)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", fontsize=8, ncol=2)
        fig.suptitle(title)
        fig.text(0.01, -0.02, f"{METHODS_FOOTER} BH family = the {k} findings tested against this outcome.",
                 fontsize=7, ha="left", va="top", wrap=True, color="#404040")
        R.save_fig(fig, fname)

    fig_pair(dur, "With: median", "Without: median", True,
             "Disease duration with vs without each imaging finding (median, IQR; unadjusted)",
             "Months from presentation to last known disease", "fig1_findings_vs_duration.png")
    for _, olab, fname in BINARY:
        if not fname:
            continue
        fig_pair(cmp_[cmp_.Outcome == olab], "With: %", "Without: %", False,
                 f"{olab} with vs without each imaging finding (unadjusted)",
                 (f"% of patients successful ({olab.replace('Success: ', '')})" if olab.startswith("Success")
                  else f"% with {olab.lower()}"), fname, xmax=100)

    R.key("n_eligible", len(base))
    R.key("n_p05_duration", int((dur["p"] < .05).sum()))
    R.key("n_q05_duration", int((dur["BH q"] < .05).sum()))
    for oc, olab, _ in BINARY:
        m = cmp_.Outcome == olab
        R.key(f"n_p05_{oc}", int((m & (cmp_["p"] < .05)).sum()))
        R.key(f"n_q05_{oc}", int((m & (cmp_["BH q"] < .05)).sum()))
    R.finish()


if __name__ == "__main__":
    main()
