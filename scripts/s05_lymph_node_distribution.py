"""
Ported from original script 14_lymph_node_analysis.py (pathology distribution + earliest physical exam only).
PATIENTS
  Eligible = all patients except "None of the above" (inclusion_criteria___10 = 1).
  A checked box = 1; blanks are missing, not negative. No patient-level symptom is assigned to a particular node.
PATHOLOGY (Fig14a)
  Across ALL intervention instances, a level counts once per patient if any instance has that finding.
  Pathology cohort = eligible patients with ANY pathology finding box checked at ANY level
  (codes 1-7 and 9 = benign; the 'oth' specimen uses code 8 for benign).
  Infected level = necrotizing granulomas (code 1) OR AFB+ (code 4) at that level.
  Levels: Ia Ib IIa IIb III IV Va Vb VI, parotid, parapharyngeal, submandibular gland, other specimen.
  NOTE: this cohort is any pathology read on any intervention; 04_afb_pathology additionally requires
  int_type 3/4 and a biop_loc box, so the two denominators can differ.
EARLIEST PHYSICAL EXAM (Fig14c, 14d_first_exam_lymph_appear)
  One exam per patient = earliest pe_dt, then lowest repeat instance, then file order (missing dates last).
  Node-level denominator = patients whose earliest exam has any lymph___* response.
  Exam level V is undivided; exam level 6 is PAROTID (not cervical level VI); 7 parapharyngeal; 8 retropharyngeal.
  Appearance denominator = earliest exams with any lymph_appear___* response.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import Report, load_raw, require, eligible_patients, num, cp_ci

PATH_LEVELS = {"lvl1a": "Level Ia", "lvl1b": "Level Ib", "lvl2a": "Level IIa", "lvl2b": "Level IIb",
               "lvl3": "Level III", "lvl4": "Level IV", "lvl5a": "Level Va", "lvl5b": "Level Vb",
               "lvl6": "Level VI", "pot": "Parotid", "pph": "Parapharyngeal",
               "smg": "Submandibular gland", "oth": "Other specimen"}
PE_LEVELS = {"lymph___1a": "Level Ia", "lymph___1b": "Level Ib", "lymph___2a": "Level IIa",
             "lymph___2b": "Level IIb", "lymph___3": "Level III", "lymph___4": "Level IV",
             "lymph___5": "Level V (undivided)", "lymph___6": "Parotid",
             "lymph___7": "Parapharyngeal", "lymph___8": "Retropharyngeal"}
FINDINGS = {"1": "Necrotizing granulomas", "2": "Non-necrotizing granulomas", "3": "Giant cells", "4": "AFB+",
            "5": "Granulation tissue", "6": "Reactive lymphadenopathy", "7": "Salivary gland tissue", "9": "Benign"}
APPEAR = {"lymph_appear___1": "Nontender", "lymph_appear___2": "Tender", "lymph_appear___3": "Fluctuant",
          "lymph_appear___4": "Soft", "lymph_appear___5": "Firm", "lymph_appear___6": "Erythematous",
          "lymph_appear___7": "Fistula", "lymph_appear___8": "Violaceous skin discoloration"}


def checked(x):
    return num(x).eq(1)


def freq_table(flags, eligible):
    """Each selected patient counted at most once per level."""
    n = len(eligible)
    rows = []
    for level in flags.columns:
        k = int(flags.reindex(eligible)[level].fillna(False).sum())
        lo, hi = cp_ci(k, n)
        rows.append({"Level": level, "Patients affected": k, "Denominator": n,
                     "Percent": 100 * k / n if n else np.nan, "95% CI low": lo, "95% CI high": hi})
    return pd.DataFrame(rows)


def bar_figure(R, t, title, filename, color):
    d = t.copy()
    fig, ax = plt.subplots(figsize=(10, max(5, 0.43 * len(d) + 1.6)))
    y = np.arange(len(d)); p = d["Percent"].fillna(0).to_numpy()
    lo = d["95% CI low"].fillna(0).to_numpy(); hi = d["95% CI high"].fillna(0).to_numpy()
    ax.barh(y, p, color=color)
    n = int(d["Denominator"].iloc[0]) if len(d) else 0
    if n:
        ax.errorbar(p, y, xerr=np.vstack([np.maximum(0, p - lo), np.maximum(0, hi - p)]),
                    fmt="none", ecolor="#303030", capsize=3, lw=1)
    for i, k in enumerate(d["Patients affected"]):
        ax.text(max(hi[i], p[i]) + 1, i, f"{k}/{n}", va="center", fontsize=8)
    ax.set_yticks(y, labels=d["Level"]); ax.invert_yaxis()
    ax.set_xlim(0, max(110, np.nanmax(hi) + 18 if len(hi) else 110))
    ax.set_xlabel("Patients with affected level (%)")
    ax.set_title(title, fontsize=10)
    R.save_fig(fig, filename)


def main():
    R = Report("05_lymph_node_distribution", "Lymph node levels: pathology-positive levels and earliest physical exam",
               "Fig14a_pathology_infected_levels, Fig14c_first_physical_exam_distribution, 14d_first_exam_lymph_appear",
               "s05_lymph_node_distribution.py", __doc__)
    df = load_raw()
    require(df, ["record_id", "redcap_repeat_instrument", "inclusion_criteria___10", "pe_dt"] + list(PE_LEVELS) + list(APPEAR))
    base, n_rec, n_excl = eligible_patients(df)
    ids = pd.Index(base.record_id, name="record_id")
    R(f"Eligible patient records (excluding explicit none-of-above): {len(ids)}")

    # ---------------- PATHOLOGY
    iv = df[df.redcap_repeat_instrument.eq("interventionsmanagement") & df.record_id.isin(ids)].copy()
    path_cols = [c for c in df if c.startswith("biop_pathread_") and "___" in c]
    path = iv[path_cols].apply(pd.to_numeric, errors="coerce")
    path["record_id"] = iv.record_id.values
    pt = path.groupby("record_id")[path_cols].max()

    def pcol(lvl, code):
        return f'biop_pathread_{lvl}___{("8" if lvl == "oth" and code == "9" else code)}'

    def pathflags(codes):
        return pd.DataFrame({label: pt[[pcol(lvl, c) for c in codes if pcol(lvl, c) in pt]].eq(1).any(axis=1)
                             for lvl, label in PATH_LEVELS.items()}, index=pt.index)

    read = pathflags(list(FINDINGS))
    primary = pathflags(["1", "4"])
    cohort = read.index[read.any(axis=1)]
    tpath = freq_table(primary, cohort)
    tpath["Patients with any read at level"] = read.reindex(cohort).sum().to_numpy()
    tpath["% positive among reads at level"] = np.where(tpath["Patients with any read at level"] > 0,
        100 * tpath["Patients affected"] / tpath["Patients with any read at level"], np.nan)
    R.section(f"PATHOLOGY: LEVELS WITH NECROTIZING GRANULOMAS OR AFB+ (Fig14a; n={len(cohort)})")
    R(f"Patients with any pathology read: {len(cohort)}; with >=1 positive level: "
      f"{int(primary.reindex(cohort).any(axis=1).sum())}")
    R.table(tpath.round(1))
    R.table_csv(tpath, "pathology_positive_levels")
    bar_figure(R, tpath, f"Fig 14a. Pathology: necrotizing granulomas or AFB+ (n={len(cohort)})\nExact 95% CI",
               "Fig14a_pathology_infected_levels.png", "#4C72B0")
    nlevel = primary.reindex(cohort).sum(axis=1).value_counts().sort_index()
    nl = nlevel.rename_axis("Number of positive levels").reset_index(name="Patients")
    R("\nNumber of pathology-positive levels per patient:"); R.table(nl)

    # ---------------- EARLIEST PHYSICAL EXAM
    pe = df[df.redcap_repeat_instrument.eq("physical_exam") & df.record_id.isin(ids)].copy()
    pe["_date"] = pd.to_datetime(pe.pe_dt, errors="coerce")
    pe["_instance"] = num(pe.redcap_repeat_instance)
    pe["_row"] = np.arange(len(pe))
    pe["_has_node_data"] = pe[list(PE_LEVELS)].apply(pd.to_numeric, errors="coerce").notna().any(axis=1)
    first = (pe.sort_values(["record_id", "_date", "_instance", "_row"], na_position="last", kind="stable")
             .drop_duplicates("record_id").set_index("record_id"))
    usable = first.index[first["_has_node_data"]]
    flags = pd.DataFrame({label: checked(first[col]) for col, label in PE_LEVELS.items()}, index=first.index)
    t = freq_table(flags, usable)
    R.section(f"EARLIEST PHYSICAL EXAM: NODE LEVELS (Fig14c; n={len(usable)})")
    R(f"Eligible patients with >=1 physical exam: {len(first)}; earliest exam has node data: {len(usable)}; "
      f"earliest exam undated: {int(first['_date'].isna().sum())}")
    R.table(t.round(1))
    R.table_csv(t, "first_exam_levels")
    bar_figure(R, t, f"Fig 14c. Physical exam: earliest documented exam (n={len(usable)})\nExact 95% CI",
               "Fig14c_first_physical_exam_distribution.png", "#DD8452")

    exams = first.loc[usable]
    vals = exams[list(APPEAR)].apply(pd.to_numeric, errors="coerce")
    elig = vals.notna().any(axis=1)
    n = int(elig.sum())
    rows = []
    for col, label in APPEAR.items():
        k = int(vals.loc[elig, col].eq(1).sum()); lo, hi = cp_ci(k, n)
        rows.append({"Level": label, "Patients affected": k, "Denominator": n,
                     "Percent": 100 * k / n if n else np.nan, "95% CI low": lo, "95% CI high": hi})
    ta = pd.DataFrame(rows)
    R.section(f"EARLIEST PHYSICAL EXAM: NODE APPEARANCE (14d_first_exam_lymph_appear; n={n})")
    R.table(ta.rename(columns={"Level": "Finding", "Patients affected": "Patients"}).round(1))
    R.table_csv(ta.rename(columns={"Level": "Finding"}), "first_exam_appearance")
    bar_figure(R, ta, f"14D First Exam: node appearance (n={n})", "14d_first_exam_lymph_appear.png", "#55A868")

    R.key("n_eligible", len(ids)); R.key("path_cohort_n", len(cohort))
    R.key("path_any_positive_level_n", int(primary.reindex(cohort).any(axis=1).sum()))
    R.key("first_exam_node_n", len(usable)); R.key("first_exam_appearance_n", n)
    R.finish()


if __name__ == "__main__":
    main()
