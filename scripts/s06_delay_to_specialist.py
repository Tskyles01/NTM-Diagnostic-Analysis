"""
Ported from original script 16_delay_to_specialist_care.py (same logic).
PATIENTS
  Eligible = all patients except "None of the above" (inclusion_criteria___10 = 1). One row per patient.
DELAY TO SPECIALIST (days) = first ENT/ID date - date of initial presentation to any physician (physpresent_dt).
  First ENT/ID date = earlier of (a) idpresent_dt (first ID visit) and (b) earliest physical exam with pe_phys = 1 (ENT).
  phys = 1 (initial physician was ENT) -> delay = 0 days.
  Excluded (not imputed): missing physpresent_dt; no dated ENT/ID visit; negative delay (contradictory dates).
INITIAL PHYSICIAN = phys (1 ENT, 2 General surgery, 3 OMFS, 4 Pediatrics/Family Medicine, 5 EM/Urgent Care, 10 Other).
OUTCOMES (patient level, at last follow-up; require followup = 1 unless stated)
  Persistent/recurrent disease = persistent_disease.
  Any complication = any comp___1-5 checked (missing if followup != 1 or all comp boxes blank).
  Fistula complication = comp___2.
  Any intervention failure = txfail = 1 on ANY intervention instance (does not require followup; blank if all blank).
TESTS (exploratory, unadjusted unless stated)
  Spearman rank correlation of delay (days) with each outcome (binary outcomes coded 0/1).
  Kruskal-Wallis across initial-physician groups with >= 2 patients.
  Sensitivity analysis: same Spearman correlations after excluding patients first seen by ENT (phys = 1).
  Adjusted model (Fig16j): logistic regression (GLM binomial) of any complication on delay per 30 days
  + age at presentation (age) + initial physician was ENT (yes/no). Fitted only if n >= 30 and >= 10 events
  and >= 10 non-events. Treatment modality is NOT adjusted for (it is a mediator).
SYMPTOM ONSET -> FIRST ENT/ID (months) = priorsymp + delay_days / 30.4375.
  priorsymp is entered in months, so onset is approximate; no onset date is invented.
  Requires BOTH a valid delay AND priorsymp. First seen by ENT -> onset-to-specialist = priorsymp.
FIGURE AXES (display only)
  Distribution and box plots (Fig16a, 16e-16h, 16l, 16m) show values up to the 95th percentile so extreme
  outliers do not stretch the axes. Hidden values are counted on each figure and printed below.
  EVERY statistic (medians, IQRs, Spearman, Kruskal-Wallis, models) still uses ALL data.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kruskal, spearmanr, mannwhitneyu
import statsmodels.api as sm
from common import Report, load_raw, require, eligible_patients, num, median_iqr, miqr_txt, ptxt, pstr, fnum


MIN_GROUP = 2
DAYS_PER_MONTH = 30.4375
AXIS_PCTL = 95   # figures display values up to this percentile; statistics always use all data
PHYS = {1: "ENT", 2: "General surgery", 3: "OMFS", 4: "Pediatrics/Family Medicine", 5: "EM/Urgent Care", 10: "Other"}


def dt(s):
    return pd.to_datetime(s, errors="coerce")


def pfmt(p):
    return "not testable" if not np.isfinite(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def axis_cap(x, pctl=AXIS_PCTL):
    """Upper axis limit for DISPLAY ONLY (pctl-th percentile of the plotted values)."""
    x = pd.Series(x, dtype=float).dropna()
    return float(np.nanpercentile(x, pctl)) if len(x) else 1.0


def hidden_note(n_hidden, cap, unit):
    return (f"{n_hidden} value(s) > {cap:.1f} {unit} not shown (included in all statistics)"
            if n_hidden else "")


def grouped(data, col, value="delay_days"):
    rows, groups, names = [], [], []
    for group, part in data.groupby(col, dropna=False):
        if pd.isna(group):
            continue
        x = part[value].dropna()
        rows.append({"Group": group, **median_iqr(x)})
        if len(x) >= MIN_GROUP and x.nunique() > 0:
            groups.append(x.to_numpy()); names.append(group)
    table = pd.DataFrame(rows, columns=["Group", "n", "median", "q1", "q3"]).sort_values("n", ascending=False)
    stat, p = np.nan, np.nan
    if len(groups) >= 2:
        try:
            stat, p = kruskal(*groups)
        except ValueError:
            pass
    return table, {"groups_tested": len(groups), "group_names": "; ".join(map(str, names)),
                   "Kruskal_Wallis_H": stat, "p_value": p}


def spearman(data, col, label, value="delay_days"):
    d = data[[value, col]].dropna()
    if len(d) < 3 or d[value].nunique() < 2 or d[col].nunique() < 2:
        return {"Outcome": label, "n": len(d), "rho": np.nan, "p_value": np.nan}
    r, p = spearmanr(d[value], d[col])
    return {"Outcome": label, "n": len(d), "rho": r, "p_value": p}


def median_bar(R, table, filename, title, xlabel, unit_fmt="{:.0f}"):
    if table.empty:
        return
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(3, 0.6 * len(t) + 1.5)))
    ax.barh(t.Group.astype(str), t["median"], color="#55A868")
    for y, (_, row) in enumerate(t.iterrows()):
        ax.text(row["median"] + t["median"].max() * 0.02 + 0.05, y,
                f"n={int(row['n'])}; IQR {unit_fmt.format(row['q1'])}-{unit_fmt.format(row['q3'])}",
                va="center", fontsize=8)
    ax.set_xlim(left=0, right=max(1, float(t["median"].max()) * 1.6 + 1))
    ax.set_xlabel(xlabel); ax.set_title(title)
    R.save_fig(fig, filename)


def main():
    R = Report("06_delay_to_specialist", "Delay to specialist (ENT/ID) care and its association with outcomes",
               "Fig16a, Fig16c, Fig16e, Fig16f, Fig16g, Fig16h, Fig16i, Fig16j (adjusted model cited in abstract), "
               "Fig16l, Fig16m, Fig16n", "s06_delay_to_specialist.py", __doc__)
    df = load_raw()
    require(df, ["record_id", "redcap_repeat_instrument", "inclusion_criteria___10", "physpresent_dt", "phys",
                 "idpresent_dt", "pe_dt", "pe_phys", "followup", "persistent_disease", "time_res", "txfail",
                 "priorsymp", "age"] + [f"comp___{i}" for i in range(1, 6)])
    base, n_rec, n_excl = eligible_patients(df)
    base = base.set_index("record_id")

    pe = df[df.redcap_repeat_instrument.eq("physical_exam")].copy()
    ent = pe[num(pe.pe_phys).eq(1)].copy()
    ent["ENT_date"] = dt(ent.pe_dt)
    earliest_ent = ent.groupby("record_id")["ENT_date"].min()

    patient = base.copy()
    patient["initial_date"] = dt(patient.physpresent_dt)
    patient["ID_date"] = dt(patient.idpresent_dt)
    patient["ENT_date"] = earliest_ent.reindex(patient.index)
    patient["first_specialist_date"] = patient[["ID_date", "ENT_date"]].min(axis=1)
    patient["first_physician_type"] = num(patient.phys).map(PHYS)
    first_ent = num(patient.phys).eq(1)
    patient["delay_days"] = (patient.first_specialist_date - patient.initial_date).dt.days.astype(float)
    m0 = first_ent & patient.initial_date.notna()
    patient.loc[m0, "delay_days"] = 0
    patient.loc[m0, "first_specialist_date"] = patient.loc[m0, "initial_date"]
    patient["delay_status"] = "eligible"
    patient.loc[patient.initial_date.isna(), "delay_status"] = "missing_initial_date"
    patient.loc[patient.initial_date.notna() & patient.delay_days.isna(), "delay_status"] = "no_dated_ENT_or_ID_visit"
    patient.loc[patient.delay_days.lt(0), "delay_status"] = "negative_delay_date_conflict"
    patient.loc[patient.delay_status.ne("eligible"), "delay_days"] = np.nan

    patient["symptom_months_before_presentation"] = num(patient.priorsymp)
    patient["onset_to_specialist_months"] = patient["symptom_months_before_presentation"] + patient["delay_days"] / DAYS_PER_MONTH
    patient["onset_status"] = "eligible"
    patient.loc[patient.delay_status.ne("eligible"), "onset_status"] = "no_valid_physician_to_specialist_delay"
    patient.loc[patient.delay_status.eq("eligible") & patient.symptom_months_before_presentation.isna(),
                "onset_status"] = "missing_priorsymp"
    patient.loc[patient.onset_status.ne("eligible"), "onset_to_specialist_months"] = np.nan

    follow = num(patient.followup).eq(1)
    patient["time_res_months"] = num(patient.time_res).where(follow)
    patient["persistent_at_followup"] = num(patient.persistent_disease).where(follow)
    comp = patient[[f"comp___{i}" for i in range(1, 6)]].apply(num)
    patient["any_complication"] = comp.eq(1).any(axis=1).astype(float)
    patient.loc[~follow | ~comp.notna().any(axis=1), "any_complication"] = np.nan
    iv = df[df.redcap_repeat_instrument.eq("interventionsmanagement")].copy()
    iv["txfail_numeric"] = num(iv.txfail)
    agg = iv.groupby("record_id").txfail_numeric.agg(lambda s: float(s.eq(1).any()) if s.notna().any() else np.nan)
    patient["any_intervention_failure"] = agg.reindex(patient.index)
    patient["fistula_complication"] = num(patient["comp___2"]).where(follow)
    patient["age_at_presentation"] = num(patient.age)
    R.patient_csv(patient[["phys", "first_physician_type", "initial_date", "ID_date", "ENT_date",
                           "first_specialist_date", "delay_days", "delay_status", "symptom_months_before_presentation",
                           "onset_to_specialist_months", "onset_status", "followup", "time_res_months",
                           "persistent_at_followup", "any_complication", "any_intervention_failure",
                           "fistula_complication", "age_at_presentation"]].reset_index(), "delay_audit")

    valid = patient[patient.delay_status.eq("eligible")].copy()
    R.section("COHORT FLOW: INITIAL PHYSICIAN -> FIRST ENT/ID VISIT")
    R(f"Eligible patients: {len(patient)}")
    R(patient.delay_status.value_counts().rename_axis("delay_status").reset_index(name="Patients").to_string(index=False))
    R(f"VALID DELAYS: {len(valid)}")

    R.section("DELAY DISTRIBUTION (Fig16a)")
    R(f"Days from initial physician visit to first ENT/ID visit: {miqr_txt(valid.delay_days)}")
    R(f"Delay = 0 days (first seen by ENT or same day): {int(valid.delay_days.eq(0).sum())}")
    fig, ax = plt.subplots(figsize=(8, 5))
    if len(valid):
        cap = axis_cap(valid.delay_days)
        n_hid = int((valid.delay_days > cap).sum())
        ax.hist(valid.delay_days[valid.delay_days <= cap], bins=min(25, max(5, int(np.sqrt(len(valid))))),
                color="#4C72B0", edgecolor="white")
        md = valid.delay_days.median()
        ax.axvline(md, color="black", ls="--", lw=1)
        ax.text(0.98, 0.97, f"median {md:.0f} days (all data)\nn = {len(valid)}"
                + (f"\n{n_hid} value(s) > {cap:.0f} days not shown\n(included in all statistics)" if n_hid else ""),
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray"))
        ax.set_xlim(0, cap * 1.02)
        R(f"Fig16a axis: delays <= {cap:.0f} days ({AXIS_PCTL}th percentile) drawn; {n_hid} longer delays not drawn")
    ax.set(xlabel="Days from initial physician visit to first ENT/ID visit", ylabel="Patients",
           title=f"Fig 16a. Specialist care delay (n={len(valid)})")
    R.save_fig(fig, "Fig16a_delay_distribution.png")

    R.section("DELAY BY INITIAL PHYSICIAN (Fig16c)")
    by_phys, kw_phys = grouped(valid, "first_physician_type")
    R.table(by_phys.round(2))
    R(f"Kruskal-Wallis across {kw_phys['groups_tested']} groups: H={kw_phys['Kruskal_Wallis_H']:.2f}, "
      f"{pstr(kw_phys['p_value'])}")
    R.table_csv(by_phys, "delay_by_initial_physician")
    median_bar(R, by_phys, "Fig16c_delay_by_initial_physician.png", "Fig 16c. Delay by initial physician",
               "Median delay (days)")
    pf = by_phys[by_phys.Group.eq("Pediatrics/Family Medicine")]
    if len(pf):
        r_ = pf.iloc[0]
        R(f"\nPediatrics/Family Medicine -> first ENT/ID: median {fnum(r_['median'])} days "
          f"(IQR {fnum(r_['q1'])}-{fnum(r_['q3'])}); n={int(r_['n'])}")
        R.key("pedsfm_delay_median", r_["median"]); R.key("pedsfm_delay_q1", r_["q1"])
        R.key("pedsfm_delay_q3", r_["q3"]); R.key("pedsfm_delay_n", int(r_["n"]))

    R.section("DELAY vs OUTCOMES: SPEARMAN (Fig16e-16h; unadjusted, exploratory)")
    binary = [("persistent_at_followup", "Persistent/recurrent disease", "Fig16e_delay_vs_persistent_disease.png"),
              ("any_complication", "Any documented complication", "Fig16f_delay_vs_complications.png"),
              ("any_intervention_failure", "Any intervention instance failed", "Fig16g_delay_vs_intervention_failure.png"),
              ("fistula_complication", "Fistula complication", "Fig16h_delay_vs_fistula.png")]
    brow = []
    for column, label, filename in binary:
        d = valid[["delay_days", column]].dropna()
        d = d[d[column].isin([0, 1])]
        a = d.loc[d[column].eq(0), "delay_days"]; b = d.loc[d[column].eq(1), "delay_days"]
        if len(d) >= 3 and d.delay_days.nunique() > 1 and d[column].nunique() > 1:
            rho, p = spearmanr(d.delay_days, d[column])
        else:
            rho, p = np.nan, np.nan
        brow.append({"Outcome": label, "N": len(d), "N_no": len(a), "N_yes": len(b),
                     "Median_delay_no_days": a.median(), "Median_delay_yes_days": b.median(),
                     "Spearman_rho": rho, "Spearman_p": p})
        fig, ax = plt.subplots(figsize=(7, 5))
        if len(a) and len(b):
            cap = axis_cap(d.delay_days)
            n_hid = int((d.delay_days > cap).sum())
            ax.boxplot([a, b], showfliers=False, widths=.5, medianprops={"color": "black", "lw": 2})
            rng_b = np.random.default_rng(16)
            for i_, grp in enumerate([a, b], 1):
                g_ = grp[grp <= cap]
                ax.scatter(i_ + rng_b.uniform(-.12, .12, len(g_)), g_, s=8, alpha=.35, color="#4C72B0", zorder=3)
            ax.set_ylim(-cap * 0.03, cap * 1.05)
            ax.set_xticks([1, 2])
            ax.set_xticklabels([f"No (n={len(a)}; median {a.median():.0f} d)", f"Yes (n={len(b)}; median {b.median():.0f} d)"])
            if n_hid:
                ax.text(0.5, -0.13, hidden_note(n_hid, cap, "days"), transform=ax.transAxes,
                        ha="center", va="top", fontsize=8, color="dimgray")
            R(f"{filename}: y-axis shows delays <= {cap:.0f} days ({AXIS_PCTL}th percentile); {n_hid} not drawn")
        else:
            ax.text(.5, .5, "Insufficient data for two groups", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([1, 2], ["No", "Yes"])
        ax.set_ylabel("Days to first ENT/ID visit")
        stat = f"Spearman rho={rho:.3f}, p={p:.3g}" if np.isfinite(p) else "Spearman test unavailable"
        ax.set_title(f"{label}\n{stat}; n={len(d)}", fontsize=11)
        R.save_fig(fig, filename)
    bt = pd.DataFrame(brow)
    R.table(bt.round(4))
    R.table_csv(bt, "delay_vs_binary_outcomes")
    cr = bt[bt.Outcome.eq("Any documented complication")].iloc[0]
    R.key("spearman_comp_rho", cr.Spearman_rho); R.key("spearman_comp_p", cr.Spearman_p); R.key("spearman_comp_n", cr.N)
    tr = spearman(valid, "time_res_months", "Time from presentation to last known disease identification (months)")
    R(f"\nDelay vs time_res (months, followup = 1): rho={tr['rho']:.3f}, {pstr(tr['p_value'])}, n={tr['n']} "
      "(no figure)")

    R.section("SENSITIVITY: EXCLUDE PATIENTS FIRST SEEN BY ENT (Fig16i)")
    referral = valid[num(valid.phys).ne(1)]
    sens = pd.DataFrame([spearman(referral, c, l) for c, l in
                         [("time_res_months", "Disease duration"), ("persistent_at_followup", "Persistent disease"),
                          ("any_complication", "Any complication"), ("any_intervention_failure", "Any intervention failure"),
                          ("fistula_complication", "Fistula complication")]])
    R(f"Patients with a valid delay who were first seen by a non-ENT physician: {len(referral)}")
    R.table(sens.round(4))
    R.table_csv(sens, "sensitivity_excluding_initial_ENT")
    fig, ax = plt.subplots(figsize=(8, 5))
    ys = np.arange(len(sens)); vals = sens.rho.to_numpy(dtype=float)
    ax.barh(ys, np.nan_to_num(vals), color="#8172B3")
    ax.set_yticks(ys, labels=sens.Outcome.tolist()); ax.invert_yaxis()
    ax.axvline(0, color="black", lw=.8); ax.set_xlabel("Spearman rho (initial ENT excluded)")
    for i, row in sens.iterrows():
        if np.isfinite(row.rho):
            ax.text(row.rho + (.012 if row.rho >= 0 else -.012), i, f"p={row.p_value:.3g}; n={int(row.n)}",
                    va="center", ha="left" if row.rho >= 0 else "right", fontsize=8)
    finite = vals[np.isfinite(vals)]
    ax.set_xlim(min(-.4, (finite.min() - .18) if len(finite) else -.4), max(.4, (finite.max() + .24) if len(finite) else .4))
    ax.set_title("Fig 16i. Sensitivity: exclude patients initially seen by ENT")
    R.save_fig(fig, "Fig16i_sensitivity_excluding_initial_ENT.png")

    R.section("ADJUSTED LOGISTIC MODELS: delay per 30 days + age + initial ENT (Fig16j = any complication)")
    mrows = []
    for col, label, filename in [("any_complication", "Any complication", "Fig16j_adjusted_complications.png"),
                                 ("fistula_complication", "Fistula complication (text only)", None)]:
        d = valid[["delay_days", "age_at_presentation", "phys", col]].copy()
        d["initial_ENT"] = num(d.phys).eq(1).astype(float)
        d["delay_30d"] = d.delay_days / 30.0
        d = d[["delay_30d", "age_at_presentation", "initial_ENT", col]].dropna()
        d = d[d[col].isin([0, 1])]
        res = {"Outcome": label, "N": len(d), "Events": int(d[col].sum()), "Adjusted_OR_per_30d": np.nan,
               "CI_low": np.nan, "CI_high": np.nan, "p_value": np.nan, "Status": "insufficient data"}
        if len(d) >= 30 and d[col].sum() >= 10 and (1 - d[col]).sum() >= 10 and d.delay_30d.nunique() > 1:
            try:
                X = sm.add_constant(d[["delay_30d", "age_at_presentation", "initial_ENT"]], has_constant="add")
                fit = sm.GLM(d[col], X, family=sm.families.Binomial()).fit()
                ci = fit.conf_int().loc["delay_30d"]
                res.update({"Adjusted_OR_per_30d": np.exp(fit.params["delay_30d"]), "CI_low": np.exp(ci.iloc[0]),
                            "CI_high": np.exp(ci.iloc[1]), "p_value": fit.pvalues["delay_30d"], "Status": "fitted"})
                R(f"\n{label}: full model (odds ratios)")
                R(pd.DataFrame({"OR": np.exp(fit.params), "CI_low": np.exp(fit.conf_int()[0]),
                                "CI_high": np.exp(fit.conf_int()[1]), "p": fit.pvalues}).round(3).to_string())
            except (ValueError, np.linalg.LinAlgError, OverflowError) as exc:
                res["Status"] = f"model failed: {type(exc).__name__}"
        mrows.append(res)
        if filename:
            fig, ax = plt.subplots(figsize=(7, 3.5))
            if res["Status"] == "fitted" and np.isfinite(res["CI_high"]):
                o = res["Adjusted_OR_per_30d"]
                ax.errorbar(o, 0, xerr=[[o - res["CI_low"]], [res["CI_high"] - o]], fmt="o", capsize=5, color="#4C72B0")
                ax.set_xscale("log"); ax.axvline(1, color="gray", linestyle="--")
                ax.set_yticks([0], ["Delay per 30 days"])
                ax.set_xlabel("Adjusted odds ratio (95% CI), logarithmic scale")
                ax.set_title(f"{label}: OR {o:.2f} ({res['CI_low']:.2f}-{res['CI_high']:.2f}); "
                             f"p={res['p_value']:.3g}; n={len(d)}")
            else:
                ax.text(.5, .5, res["Status"], ha="center", va="center", transform=ax.transAxes); ax.set_axis_off()
            R.save_fig(fig, filename)
    mt = pd.DataFrame(mrows)
    R("\nSummary (OR per 30-day delay, adjusted for age and initial ENT yes/no):")
    R.table(mt.round(3))
    R.table_csv(mt, "adjusted_logistic_models")
    m1 = mrows[0]
    for k_ in ["N", "Events", "Adjusted_OR_per_30d", "CI_low", "CI_high", "p_value", "Status"]:
        R.key(f"adj_comp_{k_}", m1[k_])

    # ===================== SYMPTOM ONSET -> FIRST ENT/ID (months)
    ov = patient[patient.onset_status.eq("eligible")].copy()
    V = "onset_to_specialist_months"
    R.section("SYMPTOM ONSET -> FIRST ENT/ID VISIT, months (Fig16l, Fig16m, Fig16n)")
    R(f"Eligible patients: {len(patient)}; valid physician->specialist delay: {len(valid)}; "
      f"excluded for missing priorsymp: {int(patient.onset_status.eq('missing_priorsymp').sum())}; "
      f"ANALYZABLE: {len(ov)}")
    parts = [ov["symptom_months_before_presentation"], ov["delay_days"] / DAYS_PER_MONTH, ov[V]]
    names = ["Onset -> first physician", "First physician -> ENT/ID", "Onset -> ENT/ID (total)"]
    for nm, x in zip(names, parts):
        R(f" {nm:28s}: {miqr_txt(x)}; mean {fnum(x.mean())}")
    on = median_iqr(ov[V])
    R.key("onset_n", on["n"]); R.key("onset_median", on["median"]); R.key("onset_q1", on["q1"]); R.key("onset_q3", on["q3"])
    on_phys, kw_on_phys = grouped(ov, "first_physician_type", value=V)
    R("\nBy initial physician (Fig16n):"); R.table(on_phys.round(2))
    R(f"Kruskal-Wallis {pstr(kw_on_phys['p_value'])}")
    R.table_csv(on_phys, "onset_to_specialist_by_initial_physician")
    ref = np.where(num(ov.phys).eq(1), "First seen by ENT", "Referred (first seen by non-ENT)")
    a_, b_ = ov.loc[ref == "First seen by ENT", V], ov.loc[ref != "First seen by ENT", V]
    p_ref = mannwhitneyu(a_, b_).pvalue if len(a_) and len(b_) else np.nan
    R(f"First seen by ENT: {miqr_txt(a_)}")
    R(f"Referred: {miqr_txt(b_)} Mann-Whitney {pstr(p_ref)}")
    oc = pd.DataFrame([spearman(ov, c, l, V) for c, l in
                       [("time_res_months", "Disease duration (time_res)"), ("persistent_at_followup", "Persistent disease"),
                        ("any_complication", "Any complication"), ("any_intervention_failure", "Any intervention failure"),
                        ("fistula_complication", "Fistula complication")]])
    R("\nOnset->specialist vs outcomes (Spearman, exploratory; no figure):"); R.table(oc.round(4))

    # Fig 16l: histogram, values above the 95th percentile not drawn
    fig, ax = plt.subplots(figsize=(8, 5))
    if len(ov):
        cap = axis_cap(ov[V]); n_over = int((ov[V] > cap).sum())
        ax.hist(ov[V][ov[V] <= cap], bins=min(30, max(5, int(np.sqrt(len(ov))))), color="#4C72B0", edgecolor="white")
        ax.axvline(on["median"], color="black", ls="--", lw=1)
        ax.text(0.98, 0.97, f"median {on['median']:.1f} mo (all data)\nIQR {on['q1']:.1f}-{on['q3']:.1f}\nn = {len(ov)}"
                + (f"\n{n_over} value(s) > {cap:.1f} mo not shown\n(included in all statistics)" if n_over else ""),
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray"))
        ax.set_xlim(0, cap * 1.02)
        R(f"Fig16l axis: values <= {cap:.1f} months ({AXIS_PCTL}th percentile) drawn; {n_over} not drawn")
    ax.set(xlabel="Months from symptom onset to first ENT/ID visit", ylabel="Patients",
           title=f"Fig 16l. Symptom onset to specialist care (n={len(ov)})")
    R.save_fig(fig, "Fig16l_onset_to_specialist_distribution.png")

    # Fig 16m: components; axis capped at the 95th percentile of the TOTAL interval
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bp = ax.boxplot(parts, vert=False, patch_artist=True, showfliers=False, widths=.5,
                    medianprops={"color": "black", "lw": 2})
    for patch, colr in zip(bp["boxes"], ["#A1C9F4", "#8DE5A1", "#4C72B0"]):
        patch.set_facecolor(colr)
    hi = axis_cap(ov[V]) if len(ov) else 1
    rng = np.random.default_rng(16)
    n_hid_m = 0
    for i, x in enumerate(parts, 1):
        x_ = x[x <= hi]; n_hid_m += int((x > hi).sum())
        ax.scatter(x_, i + rng.uniform(-.15, .15, len(x_)), s=8, alpha=.35, color="k", zorder=3)
    ax.set_xlim(-0.2, hi * 1.05)
    ax.set_yticks([1, 2, 3], [f"{nm}\nmedian {np.nanmedian(x):.1f} mo" for nm, x in zip(names, parts)])
    ax.set_xlabel(f"Months (axis shown to {hi:.1f} mo = {AXIS_PCTL}th percentile of total; "
                  f"{n_hid_m} point(s) beyond not drawn; boxes and medians use all data)", fontsize=8)
    ax.set_title(f"Fig 16m. Where the time goes: symptom onset to specialist care (n={len(ov)})")
    R.save_fig(fig, "Fig16m_onset_to_specialist_components.png")

    median_bar(R, on_phys, "Fig16n_onset_to_specialist_by_initial_physician.png",
               f"Fig 16n. Onset to specialist by initial physician (Kruskal-Wallis p={pfmt(kw_on_phys['p_value'])})",
               "Median months from symptom onset to first ENT/ID visit", "{:.1f}")
    R.key("valid_delay_n", len(valid))
    ov_ = median_iqr(valid.delay_days)
    R.key("delay_median", ov_["median"]); R.key("delay_q1", ov_["q1"]); R.key("delay_q3", ov_["q3"])
    R("\nAll associations are exploratory. Spearman with a 0/1 outcome compares delay ranks between groups.")
    R(f"Figure axes are capped at the {AXIS_PCTL}th percentile for readability; all statistics use every patient.")
    R.finish()


if __name__ == "__main__":
    main()
