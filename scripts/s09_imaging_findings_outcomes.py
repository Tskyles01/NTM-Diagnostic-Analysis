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
TESTS (unadjusted, exploratory)
  Duration: median (IQR) with vs without the finding; Mann-Whitney U test.
  Complications: % with vs without; Fisher exact test; unadjusted odds ratio with Haldane-corrected 95% CI
  (0.5 added to every cell only when a cell is 0).
  Multiple testing: Benjamini-Hochberg false-discovery-rate q-values across all 14 findings within each outcome.
  q < 0.05 = unlikely to be a chance finding after accounting for the number of tests.
FIGURES
  fig1_findings_vs_duration: median duration (IQR) with vs without each finding (US left, CT right).
  fig2_findings_vs_complications: % with any complication with vs without each finding (US left, CT right).
  fig3_findings_vs_fistula: same for fistula complication.
  fig4-fig7: % treatment success with vs without each finding for all interventions combined (fig4),
  complete excision (fig5), NTM-directed antibiotics (fig6), and I&D or curettage (fig7).
"""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from common import Report, load_raw, require, eligible_patients, num, median_iqr, miqr_txt, fnum, ptxt, pstr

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


def patient_findings(im, code, boxes):
    """Patient x finding (bool) for evaluable patients of one modality."""
    s = im[num(im.im_type).eq(code)]
    flags = s[list(boxes)].apply(pd.to_numeric, errors="coerce").eq(1)
    rec = flags.any(axis=1)
    pf = flags[rec].groupby(s.loc[rec, "record_id"]).any()
    return pf.rename(columns=boxes), int(len(s)), int(rec.sum())


def odds_ratio(a, b, c, d):
    if 0 in (a, b, c, d):
        a, b, c, d = a + .5, b + .5, c + .5, d + .5
    orr = a * d / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return orr, np.exp(np.log(orr) - 1.96 * se), np.exp(np.log(orr) + 1.96 * se)


def add_q(df, pcol):
    df = df.copy()
    ok = df[pcol].notna()
    df["BH q"] = np.nan
    if ok.any():
        df.loc[ok, "BH q"] = multipletests(df.loc[ok, pcol], method="fdr_bh")[1]
    return df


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
                          "Patient success %": 100 * out[key].eq(1).mean() / out[key].notna().mean()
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

    dur_rows, comp_rows = [], []
    for mod, code, boxes in MODS:
        pf, n_studies, n_rec_studies = patient_findings(im, code, boxes)
        R(f"\n{mod}: {n_studies} studies, {n_rec_studies} with findings recorded; evaluable patients: {len(pf)}")
        for f in pf.columns:
            has = pf[f]
            # duration
            dd = out.loc[pf.index, "duration"]
            a, b = dd[has].dropna(), dd[~has].dropna()
            p = mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan
            ma, mb = median_iqr(a), median_iqr(b)
            dur_rows.append({"Modality": mod, "Finding": f, "With: n": ma["n"], "With: median": ma["median"],
                             "With: Q1": ma["q1"], "With: Q3": ma["q3"], "Without: n": mb["n"],
                             "Without: median": mb["median"], "Without: Q1": mb["q1"], "Without: Q3": mb["q3"],
                             "Mann-Whitney p": p})
            # complications
            for oc, olab in [("any_comp", "Any complication"), ("fistula", "Fistula complication")] + \
                    [(k, l) for k, l, _ in SUCCESS]:
                o = out.loc[pf.index, oc]
                keep = o.notna()
                h, y = has[keep], o[keep].eq(1)
                A, B = int((h & y).sum()), int((h & ~y).sum())
                C, D = int((~h & y).sum()), int((~h & ~y).sum())
                p = fisher_exact([[A, B], [C, D]])[1] if (A + B) and (C + D) else np.nan
                orr, lo, hi = odds_ratio(A, B, C, D) if (A + B) and (C + D) else (np.nan,) * 3
                comp_rows.append({"Modality": mod, "Finding": f, "Outcome": olab,
                                  "With: n": A + B, "With: events": A, "With: %": 100 * A / (A + B) if A + B else np.nan,
                                  "Without: n": C + D, "Without: events": C,
                                  "Without: %": 100 * C / (C + D) if C + D else np.nan,
                                  "OR": orr, "OR 95% CI low": lo, "OR 95% CI high": hi, "Fisher p": p})

    dur = add_q(pd.DataFrame(dur_rows), "Mann-Whitney p")
    cmp_ = pd.DataFrame(comp_rows)
    cmp_ = pd.concat([add_q(cmp_[cmp_.Outcome == o], "Fisher p") for o in cmp_.Outcome.unique()])

    R.section("DISEASE DURATION (months) WITH vs WITHOUT EACH FINDING (fig1)")
    show = dur.copy()
    show["With: median (IQR)"] = [f"{fnum(m)} ({fnum(q1)}-{fnum(q3)})" for m, q1, q3 in
                                  zip(dur["With: median"], dur["With: Q1"], dur["With: Q3"])]
    show["Without: median (IQR)"] = [f"{fnum(m)} ({fnum(q1)}-{fnum(q3)})" for m, q1, q3 in
                                     zip(dur["Without: median"], dur["Without: Q1"], dur["Without: Q3"])]
    show["p"] = show["Mann-Whitney p"].map(ptxt); show["q"] = show["BH q"].map(ptxt)
    R.table(show[["Modality", "Finding", "With: n", "With: median (IQR)", "Without: n", "Without: median (IQR)", "p", "q"]])
    R.table_csv(dur, "findings_vs_duration")

    figmap = {"Any complication": "fig2", "Fistula complication": "fig3",
              **{l: (fn.split("_")[0] if fn else "text only") for _, l, fn in SUCCESS}}
    for olab in ["Any complication", "Fistula complication"] + [l for _, l, _ in SUCCESS]:
        if olab.startswith("Success"):
            R.section(f"{olab.upper()} (% successful) WITH vs WITHOUT EACH FINDING ({figmap[olab]}); OR > 1 = more success")
        else:
            R.section(f"{olab.upper()} WITH vs WITHOUT EACH FINDING ({figmap[olab]})")
        s = cmp_[cmp_.Outcome == olab].copy()
        s["With"] = [f"{e}/{n} ({p:.1f}%)" if n else "0/0" for e, n, p in zip(s["With: events"], s["With: n"], s["With: %"])]
        s["Without"] = [f"{e}/{n} ({p:.1f}%)" if n else "0/0" for e, n, p in zip(s["Without: events"], s["Without: n"], s["Without: %"])]
        s["OR (95% CI)"] = [f"{fnum(o)} ({fnum(l)}-{fnum(h)})" for o, l, h in zip(s.OR, s["OR 95% CI low"], s["OR 95% CI high"])]
        s["p"] = s["Fisher p"].map(ptxt); s["q"] = s["BH q"].map(ptxt)
        R.table(s[["Modality", "Finding", "With", "Without", "OR (95% CI)", "p", "q"]])
    R.table_csv(cmp_, "findings_vs_complications")

    R.section("SUMMARY: FINDINGS WITH p < 0.05 (q = Benjamini-Hochberg across the 14 findings)")
    for _, r in dur[dur["Mann-Whitney p"] < .05].iterrows():
        R(f"Duration - {r.Modality} {r.Finding}: median {fnum(r['With: median'])} vs {fnum(r['Without: median'])} "
          f"months; {pstr(r["Mann-Whitney p"])}, q {ptxt(r["BH q"])}")
    for _, r in cmp_[cmp_["Fisher p"] < .05].iterrows():
        R(f"{r.Outcome} - {r.Modality} {r.Finding}: {r['With: %']:.1f}% vs {r['Without: %']:.1f}%; "
          f"OR {fnum(r.OR)} ({fnum(r['OR 95% CI low'])}-{fnum(r['OR 95% CI high'])}); "
          f"{pstr(r["Fisher p"])}, q {ptxt(r["BH q"])}")
    R("\nAll comparisons are unadjusted and exploratory. A finding 'absent' means not reported on any study with")
    R("findings recorded. Duration reflects time to last known disease, which also depends on follow-up length.")

    # ------------------------------------------------------------------ figures
    def fig_pair(df, ycol_with, ycol_without, err, title, xlabel, fname, xmax=None, annot=None):
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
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
            top = (s["With: Q3"] if err else s[ycol_with]).combine(s["Without: Q3"] if err else s[ycol_without], max)
            for i, r in s.iterrows():
                ax.text(top[i] + (xmax or top.max()) * .02, i, annot(r), va="center", fontsize=7)
            ax.set_yticks(y, s.Finding, fontsize=8); ax.invert_yaxis()
            ax.set_xlim(0, xmax or float(np.nanmax(top)) * 1.45 + .1)
            ax.set_xlabel(xlabel); ax.set_title(mod)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", fontsize=8, ncol=2)
        fig.suptitle(title)
        R.save_fig(fig, fname)

    fig_pair(dur, "With: median", "Without: median", True,
             "Disease duration with vs without each imaging finding (median, IQR; unadjusted)",
             "Months from presentation to last known disease", "fig1_findings_vs_duration.png",
             annot=lambda r: f"n={int(r['With: n'])}/{int(r['Without: n'])}; p={ptxt(r['Mann-Whitney p'])}")
    for olab, fname in [("Any complication", "fig2_findings_vs_complications.png"),
                        ("Fistula complication", "fig3_findings_vs_fistula.png")] + \
            [(l, fn) for _, l, fn in SUCCESS if fn]:
        fig_pair(cmp_[cmp_.Outcome == olab], "With: %", "Without: %", False,
                 f"{olab} with vs without each imaging finding (unadjusted)",
                 (f"% of patients successful ({olab.replace('Success: ', '')})" if olab.startswith("Success")
                  else f"% with {olab.lower()}"), fname,
                 xmax=110, annot=lambda r: f"OR {fnum(r.OR)}; p={ptxt(r['Fisher p'])}")

    R.key("n_eligible", len(base))
    R.key("n_sig_duration", int((dur["Mann-Whitney p"] < .05).sum()))
    for k, l, _ in SUCCESS:
        R.key(f"n_sig_{k}", int(((cmp_.Outcome == l) & (cmp_["Fisher p"] < .05)).sum()))
    R.key("n_sig_any_comp", int(((cmp_.Outcome == "Any complication") & (cmp_["Fisher p"] < .05)).sum()))
    R.finish()


if __name__ == "__main__":
    main()
