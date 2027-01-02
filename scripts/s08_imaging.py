r"""
IMAGING: findings, use, timing, and associations with pathology, exam, species, and outcomes.

PATIENTS
  Eligible = all patients except "None of the above" (inclusion_criteria___10 = 1). Same rule as every script.
IMAGING STUDY = one row of the repeating 'imaging' instrument of an eligible patient.
  Modality = im_type (1 US, 2 CT, 3 MRI, 4 CXR). Studies without a modality are counted but not classified.

PART 1  FINDINGS BY MODALITY (fig1)
  US: im_us___1-7; CT: im_ct___1-7 (checkboxes). Denominator = studies of that modality with >= 1 box checked
  ("findings recorded"). An unchecked box = not reported, NOT a confirmed absence. Studies with no box checked
  are counted separately. Patient-level: patient counted once if any study of that modality shows the finding.
PART 2  IMAGING USE (fig2, fig3, fig4)
  Studies per patient; patients with each modality; CT or MRI AFTER a prior US (by im_dt; same-day = not after);
  CXR pulmonary-nodule yield (im_cxr_nod 1 / (1 + 0)); use by initial physician (phys), by site
  (redcap_data_access_group) and by 5-year period of initial presentation (physpresent_dt).
PART 3  TIMING (fig5)
  Days from initial presentation to any physician (physpresent_dt) to first imaging (im_dt).
  Imaging dated BEFORE physpresent_dt is a date conflict: reported, excluded from timing statistics.
  First specialist date = same rule as 06_delay_to_specialist: earlier of idpresent_dt and the earliest physical
  exam with pe_phys = 1 (ENT); phys = 1 (first physician ENT) -> first specialist date = physpresent_dt.
  A study is "before specialist" if im_dt < first specialist date (same day = at/after specialist).
  Patients without a valid first specialist date are excluded from this part only.
PART 4  IMAGING vs PATHOLOGY, EXAM AND SPECIES (fig6; text tables)
  Imaging necrosis = US central necrosis (im_us___2) OR CT necrotic foci (im_ct___4) on any study.
  Imaging skin involvement = im_us___5 OR im_ct___5. Imaging gland involvement = im_us___6 OR im_ct___7.
  Only patients with findings recorded on >= 1 US/CT study are evaluated (unrecorded != negative).
  Pathology: necrotizing granulomas = any biop_pathread_*___1 on any intervention; pathology cohort = any
  pathology box checked (same as 05_lymph_node_distribution). Parotid/SMG positive = necrotizing granulomas
  or AFB+ at pot or smg.
  First exam: earliest physical exam (same rule as 05); skin signs = erythematous, fistula or violaceous
  (lymph_appear___6/7/8); denominator = earliest exams with any lymph_appear response.
  Species: MAC vs non-MAC using the rules of 07_ntm_species (patients with a named species only).
  Reported: 2x2 counts, % agreement and Cohen's kappa (descriptive), plus the STANDARD association test
  (Fisher exact p, conditional OR with exact 95% CI). Holm family = the 5 comparisons in fig6. Exploratory.
PART 5  IMAGING FEATURES vs OUTCOMES (fig7)
  Outcomes at last follow-up, require followup = 1 (same rules as 06): any complication (comp___1-5),
  fistula complication (comp___2), persistent/recurrent disease (persistent_disease).
  Features = patient-level any-study features above plus US calcifications (im_us___7) and CT ring
  enhancement (im_ct___3). Standard test: Fisher exact p, conditional OR (exact 95% CI).
  Holm family = the 5 features tested against ONE outcome (3 families). Unadjusted, exploratory.
PART 6  LESION SIZE (fig8)
  Size = lesion_dim1 (largest dimension, cm; US only by branching logic) from the patient's FIRST US with a
  size recorded (earliest im_dt, then instance). Values are not altered; sizes > 10 cm are counted and flagged.
  Size vs months of symptoms before presentation (priorsymp): Spearman. Size vs complete excision (any
  int_type 4), MAC vs non-MAC, and outcomes: Mann-Whitney (difference in medians). Holm family = the
  Spearman test plus the 5 Mann-Whitney tests in fig8 (6 tests). Exploratory.
STATISTICS (all parts): the same functions from common.py are used for every comparison, so every table and
  figure shows n with/without, effect size, p and Holm p in the same format. Holm correction is applied only
  within each analysis family named above, never across parts or scripts.
NOT ANALYSED: radiologist free text (im_radread) - would need a validated text classifier.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (Report, load_raw, require, eligible_patients, num, cp_ci, fmt, miqr_txt, median_iqr, fnum,
                    p_label, agreement, compare_binary, compare_continuous, compare_spearman, add_holm,
                    stat_annotation, stats_footer, format_stats_table)
from s07_ntm_species import classify as classify_species

MOD = {1: "Ultrasound", 2: "CT", 3: "MRI", 4: "Chest radiograph"}
US = {"im_us___1": "Heterogeneously echoic nodes", "im_us___2": "Central necrosis", "im_us___3": "Loss of nodal architecture",
      "im_us___4": "Extranodal eruption", "im_us___5": "Skin/dermis involvement",
      "im_us___6": "Parotid/submandibular gland involvement", "im_us___7": "Calcifications"}
CT = {"im_ct___1": "Fat stranding", "im_ct___2": "Asymmetric adenopathy", "im_ct___3": "Low-density ring enhancement",
      "im_ct___4": "Necrotic foci", "im_ct___5": "Skin involvement", "im_ct___6": "Subcutaneous tissue involvement",
      "im_ct___7": "Parotid/submandibular gland involvement"}
PHYS = {1: "ENT", 2: "General surgery", 3: "OMFS", 4: "Pediatrics/Family Medicine", 5: "EM/Urgent Care", 10: "Other"}
COLORS = {"Ultrasound": "#4C72B0", "CT": "#DD8452", "MRI": "#55A868", "Chest radiograph": "#8172B3"}
dt = lambda s: pd.to_datetime(s, errors="coerce")


def checked(df, cols):
    return df[cols].apply(pd.to_numeric, errors="coerce").eq(1)


def with_without_panel(ax, s, labels, xmax, xlabel, title):
    """Standard with-vs-without bar panel used by fig6, fig7 and fig8 (same colours, layout and annotation)."""
    y = np.arange(len(s)); h = .38
    w = s["With: %"] if "With: %" in s else s["With: median"]
    wo = s["Without: %"] if "Without: %" in s else s["Without: median"]
    ax.barh(y - h / 2, w, h, color="#c05621")
    ax.barh(y + h / 2, wo, h, color="#a0aec0")
    top = w.combine(wo, max).fillna(0)
    for i in range(len(s)):
        ax.text(top.iloc[i] + xmax * .02, i, stat_annotation(s.iloc[i]), va="center", fontsize=6.5)
    ax.set_yticks(y, labels, fontsize=8); ax.invert_yaxis()
    ax.set_xlim(0, xmax * 2.0)
    ax.set_xticks([t for t in ax.get_xticks() if 0 <= t <= xmax * 1.001])
    ax.set_xlabel(xlabel); ax.set_title(title, fontsize=10)


def finding_table(studies, boxes):
    rec = checked(studies, list(boxes)).any(axis=1)
    s = studies[rec]
    flags = checked(s, list(boxes))
    n = len(s)
    rows = []
    for col, lab in boxes.items():
        k = int(flags[col].sum()); lo, hi = cp_ci(k, n)
        rows.append({"Finding": lab, "Studies": k, "Denominator": n, "Percent": 100 * k / n if n else np.nan,
                     "95% CI low": lo, "95% CI high": hi,
                     "Patients (any study)": int(s.loc[flags[col], "record_id"].nunique())})
    return pd.DataFrame(rows).sort_values("Studies", ascending=False), int(rec.sum()), int((~rec).sum()), s


def hbar(ax, t, color, title):
    y = np.arange(len(t)); p = t.Percent.to_numpy()
    ax.barh(y, p, color=color)
    ax.errorbar(p, y, xerr=[p - t["95% CI low"], t["95% CI high"] - p], fmt="none", ecolor="#303030", capsize=3, lw=1)
    for i, (k, n, hi) in enumerate(zip(t.Studies, t.Denominator, t["95% CI high"])):
        ax.text(hi + 1, i, f"{k}/{n}", va="center", fontsize=8)
    ax.set_yticks(y, labels=t.Finding); ax.invert_yaxis(); ax.set_xlim(0, 110)
    ax.set_xlabel("% of studies with findings recorded (exact 95% CI)"); ax.set_title(title, fontsize=10)


def main():
    R = Report("08_imaging", "Imaging: findings, use, timing, and associations",
               "fig1_findings_by_modality, fig2_imaging_per_patient, fig3_imaging_by_period, fig4_imaging_by_group, "
               "fig5_imaging_timing, fig6_imaging_vs_pathology_exam, fig7_features_vs_outcomes, fig8_lesion_size",
               "s08_imaging.py", __doc__)
    d = load_raw()
    need = ["record_id", "redcap_repeat_instrument", "redcap_repeat_instance", "inclusion_criteria___10", "im_type",
            "im_dt", "lesion_dim1", "im_cxr_nod", "physpresent_dt", "phys", "idpresent_dt", "pe_dt", "pe_phys",
            "priorsymp", "followup", "persistent_disease", "int_type", "biop_culture_results", "biop_pcr_results"]
    require(d, need + list(US) + list(CT) + [f"comp___{i}" for i in range(1, 6)])
    base, n_rec, n_excl = eligible_patients(d)
    base = base.set_index("record_id")
    ids = base.index

    im = d[d.redcap_repeat_instrument.eq("imaging") & d.record_id.isin(ids)].copy()
    im["mod"] = num(im.im_type).map(MOD)
    im["date"] = dt(im.im_dt)
    im["inst"] = num(im.redcap_repeat_instance)
    pts_img = im.record_id.unique()

    # ================================================================ PART 1
    R.section("PART 1. FINDINGS BY MODALITY (fig1_findings_by_modality)")
    R(f"Eligible patients: {len(ids)}; imaging studies: {len(im)}; patients with >= 1 study: {len(pts_img)}; "
      f"studies with no modality: {int(im['mod'].isna().sum())}")
    tus, us_rec, us_none, us_s = finding_table(im[im["mod"].eq("Ultrasound")], US)
    tct, ct_rec, ct_none, ct_s = finding_table(im[im["mod"].eq("CT")], CT)
    R(f"\nULTRASOUND: {us_rec + us_none} studies; findings recorded on {us_rec}; no finding box checked on {us_none}")
    R.table(tus.round(1)); R.table_csv(tus, "us_findings")
    R(f"\nCT: {ct_rec + ct_none} studies; findings recorded on {ct_rec}; no finding box checked on {ct_none}")
    R.table(tct.round(1)); R.table_csv(tct, "ct_findings")
    mri = im[im["mod"].eq("MRI")]
    R(f"\nMRI: {len(mri)} studies in {mri.record_id.nunique()} patients (no structured MRI findings in REDCap).")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    hbar(axes[0], tus, COLORS["Ultrasound"], f"Ultrasound findings (n = {us_rec} studies with findings recorded)")
    hbar(axes[1], tct, COLORS["CT"], f"CT findings (n = {ct_rec} studies with findings recorded)")
    R.save_fig(fig, "fig1_findings_by_modality.png")

    # ================================================================ PART 2
    R.section("PART 2. IMAGING USE (fig2, fig3, fig4)")
    per = im.groupby("record_id").size().reindex(ids, fill_value=0)
    R(f"Studies per eligible patient: {miqr_txt(per)}")
    R(f"Studies per imaged patient:   {miqr_txt(per[per > 0])}")
    R(f"Patients with no imaging: {fmt(int((per == 0).sum()), len(ids))}")
    modpts = []
    for m in MOD.values():
        k = im.loc[im["mod"].eq(m), "record_id"].nunique()
        modpts.append({"Modality": m, "Studies": int(im["mod"].eq(m).sum()), "Patients": k,
                       "% of eligible": 100 * k / len(ids), "% of imaged": 100 * k / len(pts_img)})
    modpts = pd.DataFrame(modpts)
    R.table(modpts.round(1)); R.table_csv(modpts, "modality_use")
    n_mods = im.dropna(subset=["mod"]).groupby("record_id")["mod"].nunique()
    R(f"Imaged patients by number of different modalities: {n_mods.value_counts().sort_index().to_dict()}")

    # CT / MRI after a prior US
    us_first = im[im["mod"].eq("Ultrasound")].groupby("record_id").date.min()
    rows = []
    for m in ["CT", "MRI"]:
        later = im[im["mod"].eq(m)].groupby("record_id").date.max()
        both = us_first.dropna().index.intersection(later.dropna().index)
        k = int((later[both] > us_first[both]).sum())
        rows.append((m, k, int(us_first.notna().sum())))
        R(f"Patients with a dated US who later had {m}: {fmt(k, int(us_first.notna().sum()))}")
    cxr = num(im.loc[im["mod"].eq("Chest radiograph"), "im_cxr_nod"])
    k, n = int(cxr.eq(1).sum()), int(cxr.isin([0, 1]).sum())
    R(f"\nChest radiograph pulmonary nodules: {fmt(k, n)} studies with a recorded answer "
      f"({im.loc[im['mod'].eq('Chest radiograph'), 'record_id'].nunique()} patients had a CXR)")
    R.key("cxr_nodule_k", k); R.key("cxr_nodule_n", n)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    vc = per.clip(upper=8).value_counts().sort_index()
    axes[0].bar([str(i) if i < 8 else "8+" for i in vc.index], vc.values, color="#4C72B0")
    for x, v in enumerate(vc.values):
        axes[0].text(x, v, str(v), ha="center", va="bottom", fontsize=8)
    axes[0].set(xlabel="Imaging studies per patient", ylabel="Patients",
                title=f"Studies per patient (n = {len(ids)} eligible; median {fnum(per.median())})")
    axes[1].barh(modpts.Modality, modpts["% of eligible"], color=[COLORS[m] for m in modpts.Modality])
    for i, r in modpts.iterrows():
        axes[1].text(r["% of eligible"] + 1, i, f"{r.Patients} pts / {r.Studies} studies", va="center", fontsize=8)
    axes[1].invert_yaxis(); axes[1].set_xlim(0, 100)
    axes[1].set(xlabel="% of eligible patients with >= 1 study", title="Patients imaged with each modality")
    R.save_fig(fig, "fig2_imaging_per_patient.png")

    # by period
    pt = pd.DataFrame(index=ids)
    pt["year"] = dt(base.physpresent_dt).dt.year
    pt["period"] = (pt.year // 5 * 5).map(lambda y: f"{int(y)}-{int(y) + 4}" if pd.notna(y) else np.nan)
    for m in MOD.values():
        pt[m] = pt.index.isin(im.loc[im["mod"].eq(m), "record_id"])
    pt["n_studies"] = per
    pt["phys"] = num(base.phys).map(PHYS)
    site_col = next((c for c in ["redcap_data_access_group", "site", "institution"] if c in base), None)
    pt["site"] = base[site_col] if site_col else np.nan

    def group_use(col):
        rows = []
        for gname, sub in pt.dropna(subset=[col]).groupby(col):
            r = {"Group": gname, "Patients": len(sub), "Median studies": sub.n_studies.median()}
            for m in MOD.values():
                r[f"% {m}"] = 100 * sub[m].mean()
            rows.append(r)
        return pd.DataFrame(rows)

    tper = group_use("period")
    R("\nImaging use by period of initial presentation (fig3):"); R.table(tper.round(1))
    R.table_csv(tper, "imaging_by_period")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for m in MOD.values():
        ax.plot(tper.Group, tper[f"% {m}"], marker="o", color=COLORS[m], label=m)
    for i, r in tper.iterrows():
        ax.text(i, -8, f"n={r.Patients}", ha="center", fontsize=8)
    ax.set_ylim(-12, 100); ax.set_ylabel("% of patients with >= 1 study"); ax.legend(fontsize=8)
    ax.set_title("Imaging use by period of initial presentation")
    R.save_fig(fig, "fig3_imaging_by_period.png")

    tphys = group_use("phys").sort_values("Patients", ascending=False)
    R("\nImaging use by initial physician (fig4, left):"); R.table(tphys.round(1)); R.table_csv(tphys, "imaging_by_initial_physician")
    tsite = group_use("site").sort_values("Patients", ascending=False) if site_col else pd.DataFrame()
    if len(tsite):
        R("\nImaging use by site (fig4, right):"); R.table(tsite.round(1)); R.table_csv(tsite, "imaging_by_site")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, t, ttl in [(axes[0], tphys, "By initial physician"), (axes[1], tsite, "By site")]:
        if t.empty:
            ax.set_axis_off(); continue
        x = np.arange(len(t)); wd = 0.2
        for j, m in enumerate(MOD.values()):
            ax.bar(x + (j - 1.5) * wd, t[f"% {m}"], wd, color=COLORS[m], label=m)
        ax.set_xticks(x, [f"{gname}\n(n={n})" for gname, n in zip(t.Group, t.Patients)], fontsize=7, rotation=20)
        ax.set_ylim(0, 100); ax.set_ylabel("% of patients with >= 1 study"); ax.set_title(ttl)
    axes[0].legend(fontsize=8)
    R.save_fig(fig, "fig4_imaging_by_group.png")

    # ================================================================ PART 3
    R.section("PART 3. TIMING OF IMAGING (fig5_imaging_timing)")
    init = dt(base.physpresent_dt)
    pe = d[d.redcap_repeat_instrument.eq("physical_exam") & d.record_id.isin(ids)]
    ent = dt(pe[num(pe.pe_phys).eq(1)].pe_dt).groupby(pe[num(pe.pe_phys).eq(1)].record_id).min()
    spec = pd.concat([dt(base.idpresent_dt), ent.reindex(ids)], axis=1).min(axis=1)
    spec[num(base.phys).eq(1)] = init[num(base.phys).eq(1)]
    spec[spec < init] = pd.NaT                           # contradictory -> excluded (as in 06)
    im["init"] = im.record_id.map(init)
    im["spec"] = im.record_id.map(spec)
    dated = im[im.date.notna() & im.init.notna()]
    conflict = dated[dated.date < dated.init]
    R(f"Dated studies with a known initial presentation date: {len(dated)}; "
      f"dated BEFORE initial presentation (date conflict, excluded): {len(conflict)} studies / "
      f"{conflict.record_id.nunique()} patients")
    ok_ = dated[dated.date >= dated.init]
    first = ok_.groupby("record_id").date.min()
    days_first = (first - init.reindex(first.index)).dt.days
    R(f"Days from initial presentation to first imaging: {miqr_txt(days_first)}")
    R(f"  First imaging > 2 years after initial presentation (possible date errors, kept): "
      f"{int((days_first > 730).sum())} patients - check in results/patient_level")
    R.patient_csv(pd.DataFrame({"record_id": days_first.index, "days_to_first_imaging": days_first.values})
                  .query("days_to_first_imaging > 730"), "long_time_to_first_imaging")
    R.patient_csv(conflict[["record_id", "im_dt", "init"]].rename(columns={"init": "physpresent_dt"}),
                  "imaging_dated_before_presentation")
    R(f"First imaging on the day of initial presentation: {fmt(int(days_first.eq(0).sum()), len(days_first))}")
    first_mod = ok_.sort_values(["record_id", "date", "inst"]).drop_duplicates("record_id")["mod"].value_counts()
    R(f"Modality of first imaging study: {first_mod.to_dict()}")

    tm = ok_[ok_.spec.notna()].copy()
    tm["before"] = tm.date < tm.spec
    R(f"\nStudies with a valid first-specialist date: {len(tm)} in {tm.record_id.nunique()} patients")
    R(f"Studies done BEFORE the first ENT/ID visit: {fmt(int(tm.before.sum()), len(tm))}")
    pb = tm.groupby("record_id").before.any()
    R(f"Patients with >= 1 study before the first ENT/ID visit: {fmt(int(pb.sum()), len(pb))}")
    tt = []
    for m in MOD.values():
        s = tm[tm["mod"].eq(m)]
        tt.append({"Modality": m, "Before ENT/ID": int(s.before.sum()), "At/after ENT/ID": int((~s.before).sum()),
                   "% before": 100 * s.before.mean() if len(s) else np.nan,
                   "Patients with this modality before ENT/ID": int(s[s.before].record_id.nunique())})
    tt = pd.DataFrame(tt)
    R.table(tt.round(1)); R.table_csv(tt, "imaging_before_after_specialist")
    nb = tm[tm.before].groupby("record_id").size().reindex(pb.index, fill_value=0)
    R(f"Studies before the first ENT/ID visit, per patient (patients with valid dates): {miqr_txt(nb)}")
    R.key("pts_imaged_before_specialist_k", int(pb.sum())); R.key("pts_imaged_before_specialist_n", len(pb))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    cap = float(np.nanpercentile(days_first, 95)) if len(days_first) else 1
    axes[0].hist(days_first[days_first <= cap], bins=25, color="#4C72B0", edgecolor="white")
    axes[0].axvline(days_first.median(), color="black", ls="--", lw=1)
    axes[0].set(xlabel="Days from first physician visit to first imaging", ylabel="Patients",
                title=f"Time to first imaging (median {fnum(days_first.median())} d; n = {len(days_first)})\n"
                      f"{int((days_first > cap).sum())} values > {cap:.0f} d not drawn (in all statistics)")
    axes[1].barh(tt.Modality, tt["Before ENT/ID"], color="#c05621", label="Before first ENT/ID visit")
    axes[1].barh(tt.Modality, tt["At/after ENT/ID"], left=tt["Before ENT/ID"], color="#a0aec0", label="At/after")
    for i, r in tt.iterrows():
        axes[1].text(r["Before ENT/ID"] + r["At/after ENT/ID"] + 3, i, f"{fnum(r['% before'], 1)}% before",
                     va="center", fontsize=8)
    axes[1].invert_yaxis(); axes[1].legend(fontsize=8); axes[1].set_xlabel("Imaging studies")
    axes[1].set_title(f"Imaging before vs after first ENT/ID visit\n{int(pb.sum())}/{len(pb)} patients imaged before specialist")
    R.save_fig(fig, "fig5_imaging_timing.png")

    # ================================================================ patient-level features
    rec_us = us_s.copy(); rec_ct = ct_s.copy()
    fx = pd.DataFrame(index=ids)
    pts_rec = set(rec_us.record_id) | set(rec_ct.record_id)

    def anyf(df, cols):
        return checked(df, cols).any(axis=1).groupby(df.record_id).any()

    feat = {"Necrosis (US central necrosis or CT necrotic foci)": (["im_us___2"], ["im_ct___4"]),
            "Skin involvement (US or CT)": (["im_us___5"], ["im_ct___5"]),
            "Gland involvement (US or CT)": (["im_us___6"], ["im_ct___7"]),
            "US calcifications": (["im_us___7"], []),
            "CT ring enhancement": ([], ["im_ct___3"])}
    for lab, (uc, cc) in feat.items():
        s = pd.Series(False, index=ids)
        if uc:
            s = s | anyf(rec_us, uc).reindex(ids, fill_value=False)
        if cc:
            s = s | anyf(rec_ct, cc).reindex(ids, fill_value=False)
        fx[lab] = s
    fx["evaluable"] = fx.index.isin(pts_rec)
    # evaluability per feature: US-only feature needs a recorded US, CT-only needs recorded CT
    ev = {lab: (set(rec_us.record_id) if uc else set()) | (set(rec_ct.record_id) if cc else set())
          for lab, (uc, cc) in feat.items()}

    # ================================================================ PART 4
    R.section("PART 4. IMAGING vs PATHOLOGY, FIRST EXAM AND SPECIES (fig6_imaging_vs_pathology_exam)")
    iv = d[d.redcap_repeat_instrument.eq("interventionsmanagement") & d.record_id.isin(ids)]
    pcols = [c for c in d if c.startswith("biop_pathread_") and "___" in c]
    pth = iv[pcols].apply(pd.to_numeric, errors="coerce").eq(1).groupby(iv.record_id).any()
    path_cohort = pth.index[pth.any(axis=1)]
    nec_path = pth[[c for c in pcols if c.endswith("___1") and "_oth___" not in c] + ["biop_pathread_oth___1"]].any(axis=1)
    gland_cols = [c for c in pcols if any(c.startswith(f"biop_pathread_{l}___") for l in ("pot", "smg"))
                  and c.split("___")[1] in ("1", "4")]
    gland_path = pth[gland_cols].any(axis=1)

    pe2 = pe.copy(); pe2["_d"] = dt(pe2.pe_dt); pe2["_i"] = num(pe2.redcap_repeat_instance); pe2["_r"] = np.arange(len(pe2))
    fe = pe2.sort_values(["record_id", "_d", "_i", "_r"], na_position="last").drop_duplicates("record_id").set_index("record_id")
    app = fe[[f"lymph_appear___{i}" for i in range(1, 9)]].apply(pd.to_numeric, errors="coerce")
    fe_ok = app.notna().any(axis=1)
    skin_exam = app[["lymph_appear___6", "lymph_appear___7", "lymph_appear___8"]].eq(1).any(axis=1)[fe_ok]

    spc = []
    for col in ["biop_culture_results", "biop_pcr_results"]:
        for rid, txt in zip(iv.record_id, iv[col]):
            for s_ in classify_species(txt):
                spc.append((rid, s_))
    spc = pd.DataFrame(spc, columns=["record_id", "species"])
    spc = spc[spc.species != "NTM, species not reported"]
    is_mac = spc.groupby("record_id").species.apply(lambda s: (s == "M. avium complex (MAC)").any())

    comps = [("Necrosis (US central necrosis or CT necrotic foci)", "Necrotizing granulomas on pathology",
              nec_path, set(path_cohort)),
             ("Gland involvement (US or CT)", "Parotid/SMG pathology positive", gland_path, set(path_cohort)),
             ("Skin involvement (US or CT)", "Skin signs at first exam (erythema/fistula/violaceous)",
              skin_exam, set(skin_exam.index)),
             ("Necrosis (US central necrosis or CT necrotic foci)", "MAC (vs other named species)",
              is_mac, set(is_mac.index)),
             ("Skin involvement (US or CT)", "MAC (vs other named species)", is_mac, set(is_mac.index))]
    agr = []
    for f_lab, o_lab, oser, oset in comps:
        both = sorted(ev[f_lab] & oset)
        a = fx.loc[both, f_lab].astype(bool); b = oser.reindex(both).fillna(False).astype(bool)
        r = compare_binary(a, b)
        ag = agreement(np.array([[int((~a & ~b).sum()), int((~a & b).sum())], [int((a & ~b).sum()), int((a & b).sum())]]))
        agr.append({"Family": "fig6", "Imaging feature": f_lab, "Compared with": o_lab, **r,
                    "% agreement": 100 * ag["percent_agreement"] if "percent_agreement" in ag else np.nan,
                    "Cohen kappa": ag.get("cohen_kappa", np.nan)})
    agr = add_holm(pd.DataFrame(agr), "Family")
    R("With / Without = % with the comparator positive when the imaging finding is present / not reported.")
    R(f"Holm family = these {int(agr['Tests in family'].iloc[0])} comparisons.")
    show = format_stats_table(agr).drop(columns=["Family"])
    show["% agreement"] = agr["% agreement"].round(1).values
    show["Cohen kappa"] = agr["Cohen kappa"].round(2).values
    R.table(show); R.table_csv(agr, "imaging_vs_pathology_exam_species")
    R("'Not reported' = finding not reported on a study with findings recorded; small species groups: interpret cautiously.")

    fig, ax = plt.subplots(figsize=(13, 4.8))
    labs = [f"{r['Imaging feature'].split(' (')[0]} ->\n{r['Compared with']}" for _, r in agr.iterrows()]
    with_without_panel(ax, agr.reset_index(drop=True), labs, 100, "% with comparator positive",
                       "Imaging findings vs pathology, first exam and species (exploratory)")
    ax.legend(["Imaging finding present", "Imaging finding not reported"], fontsize=8, loc="lower right")
    stats_footer(fig, f"Holm family = the {int(agr['Tests in family'].iloc[0])} comparisons in this figure.")
    R.save_fig(fig, "fig6_imaging_vs_pathology_exam.png")

    # ================================================================ PART 5
    R.section("PART 5. IMAGING FEATURES vs OUTCOMES (fig7_features_vs_outcomes; unadjusted, exploratory)")
    follow = num(base.followup).eq(1)
    comp_ = base[[f"comp___{i}" for i in range(1, 6)]].apply(num)
    outc = pd.DataFrame(index=ids)
    outc["Any complication"] = comp_.eq(1).any(axis=1).astype(float).where(follow & comp_.notna().any(axis=1))
    outc["Fistula complication"] = num(base.comp___2).where(follow)
    outc["Persistent/recurrent disease"] = num(base.persistent_disease).where(follow)
    orow = []
    for f_lab in feat:
        for o in outc.columns:
            pts = [p for p in ev[f_lab] if p in outc.index and outc.at[p, o] in (0, 1)]
            a = fx.loc[pts, f_lab].astype(bool); b = outc.loc[pts, o].eq(1)
            orow.append({"Outcome": o, "Feature": f_lab, **compare_binary(a, b)})
    ot = add_holm(pd.DataFrame(orow), "Outcome")
    for o in outc.columns:
        s_ = ot[ot.Outcome == o]
        R(f"\n{o} (Holm family = {int(s_['Tests in family'].iloc[0])} features):")
        R.table(format_stats_table(s_).drop(columns=["Outcome"]))
    R.table_csv(ot, "imaging_features_vs_outcomes")

    fig, axes = plt.subplots(1, len(outc.columns), figsize=(22, 5.2))
    for ax, o in zip(axes, outc.columns):
        s_ = ot[ot.Outcome == o].reset_index(drop=True)
        with_without_panel(ax, s_, [x.split(" (")[0] for x in s_.Feature], 100, f"% with {o.lower()}", o)
    axes[0].legend(["Feature present", "Not reported"], fontsize=8, loc="lower right")
    fig.suptitle("Imaging features vs outcomes at last follow-up (unadjusted, exploratory)")
    stats_footer(fig, "Holm family = the 5 features tested against each outcome (one family per panel).")
    R.save_fig(fig, "fig7_features_vs_outcomes.png")

    # ================================================================ PART 6
    R.section("PART 6. LESION SIZE ON FIRST ULTRASOUND (fig8_lesion_size)")
    u = im[im["mod"].eq("Ultrasound")].copy()
    u["size"] = num(u.lesion_dim1)
    u = u[u["size"].notna()].sort_values(["record_id", "date", "inst"], na_position="last").drop_duplicates("record_id")
    size = u.set_index("record_id")["size"]
    R(f"Patients with a US size recorded: {len(size)}; largest dimension (cm): {miqr_txt(size)}")
    R(f"Sizes > 10 cm (kept, please verify): {int((size > 10).sum())}; sizes = 0: {int((size == 0).sum())}")
    m = median_iqr(size); R.key("size_n", m["n"]); R.key("size_median", m["median"])
    ps = num(base.priorsymp).reindex(size.index)
    dd = pd.concat([size, ps], axis=1, keys=["size", "ps"]).dropna()
    exc = iv[num(iv.int_type).eq(4)].record_id.unique()
    rows6 = [{"Family": "fig8", "Comparison": "Size vs months of symptoms before presentation",
              "Group A": "", "Group B": "", **compare_spearman(dd["size"], dd.ps)}]
    groups = [("Complete excision (any)", pd.Series(size.index.isin(exc), index=size.index), "Yes", "No"),
              ("Species", is_mac.reindex(size.index), "MAC", "Other named species")]
    for o in outc.columns:
        groups.append((o, outc[o].reindex(size.index).map({1.0: True, 0.0: False}), "Yes", "No"))
    for lab, gser, yl, nl in groups:
        gser = gser.dropna().astype(bool)
        rows6.append({"Family": "fig8", "Comparison": lab, "Group A": yl, "Group B": nl,
                      **compare_continuous(size[gser[gser].index], size[gser[~gser].index])})
    st = add_holm(pd.DataFrame(rows6), "Family")
    sp = st.iloc[0]
    mw = st.iloc[1:].reset_index(drop=True)
    R(f"Holm family = these {int(st['Tests in family'].iloc[0])} tests (Spearman + Mann-Whitney).")
    R(f"Size vs months of symptoms: rho={fnum(sp.rho, 3)}; {p_label(sp.p)}; {p_label(sp['Holm p'], 'Holm p')}; n={int(sp.n)}")
    R.table(format_stats_table(mw).drop(columns=["Family", "rho"], errors="ignore"))
    R.table_csv(st, "lesion_size_comparisons")

    fig, axes = plt.subplots(1, 3, figsize=(22, 5))
    cap = float(np.nanpercentile(size, 99)) if len(size) else 1
    axes[0].hist(size[size <= cap], bins=20, color="#4C72B0", edgecolor="white")
    axes[0].axvline(size.median(), color="black", ls="--", lw=1)
    axes[0].set(xlabel="Largest dimension on first US (cm)", ylabel="Patients",
                title=f"Lesion size (median {fnum(size.median())} cm; n = {len(size)})\n"
                      f"{int((size > cap).sum())} values > {cap:.1f} cm not drawn")
    axes[1].scatter(dd.ps, dd["size"], s=12, alpha=.5, color="#4C72B0")
    axes[1].set(xlabel="Months of symptoms before presentation", ylabel="Size (cm)",
                title=f"Size vs symptom duration\n{stat_annotation(sp)}")
    bx = mw.dropna(subset=["With: median", "Without: median"]).reset_index(drop=True)
    xmax = float(np.nanmax(bx[["With: median", "Without: median"]].values)) if len(bx) else 1
    with_without_panel(axes[2], bx, [f"{c}\n({a} vs {b})" for c, a, b in zip(bx.Comparison, bx["Group A"], bx["Group B"])],
                       xmax, "Median size (cm)", "Median size by group")
    axes[2].legend(["Group A", "Group B"], fontsize=7, loc="lower right")
    stats_footer(fig, f"Holm family = the {int(st['Tests in family'].iloc[0])} tests in this figure.")
    R.save_fig(fig, "fig8_lesion_size.png")

    R.key("n_eligible", len(ids)); R.key("imaging_studies", len(im)); R.key("imaged_patients", len(pts_img))
    R.key("us_recorded", us_rec); R.key("ct_recorded", ct_rec)
    R("\nAll associations are unadjusted and exploratory. Radiologist free text (im_radread) was not analysed.")
    R.finish()


if __name__ == "__main__":
    main()
