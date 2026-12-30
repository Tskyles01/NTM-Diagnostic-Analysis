"""
COHORT
  Eligible = every patient (one non-repeating row each) EXCEPT patients with the inclusion criterion
             "None of the above" checked (inclusion_criteria___10 = 1). Same rule in every script.
DEMOGRAPHICS
  Age = age (auto-calculated age at presentation, years). Sex = sex (F / M); % female uses patients with sex recorded.
  Country = country (country of residence). Institution = redcap_data_access_group, IF the export contains it
  (otherwise the number of institutions must be reported from the study records).
  Study years = calendar years of physpresent_dt (date of initial presentation to any physician).
PRESENTATION
  Symptom duration before initial presentation = priorsymp (months, entered by the abstractor; not from dates).
  Initial physician = phys (1 ENT, 2 General surgery, 3 OMFS, 4 Pediatrics/Family Medicine, 5 EM/Urgent Care, 10 Other).
IMAGING
  One imaging study = one row of the repeating 'imaging' instrument belonging to an eligible patient.
  Modality = im_type (1 US, 2 CT, 3 MRI, 4 CXR). Percentages use studies with a recorded modality.
"""
import numpy as np
import pandas as pd
from common import Report, load_raw, require, eligible_patients, num, fmt, miqr_txt, median_iqr

PHYS = {1: "ENT", 2: "General surgery", 3: "OMFS", 4: "Pediatrics/Family Medicine", 5: "EM/Urgent Care", 10: "Other"}
IM = {1: "Ultrasound", 2: "CT", 3: "MRI", 4: "Chest radiograph"}
IM_KEY = {1: "us", 2: "ct", 3: "mri", 4: "cxr"}


def main():
    R = Report("01_cohort_presentation_imaging", "Cohort, demographics, presentation timing and imaging use",
               "none (text results only)", "s01_cohort_presentation_imaging.py", __doc__)
    d = load_raw()
    require(d, ["record_id", "redcap_repeat_instrument", "inclusion_criteria___10"])
    base, n_rec, n_excl = eligible_patients(d)

    R.section("COHORT")
    R(f"Patient records in export: {n_rec}")
    R(f"Excluded: 'None of the above' inclusion criterion: {n_excl}")
    R(f"ELIGIBLE PATIENTS (denominator for the whole paper): {len(base)}")
    R.key("n_records", n_rec); R.key("n_excluded_none", n_excl); R.key("n_eligible", len(base))

    R.section("DEMOGRAPHICS")
    if "age" in base:
        m = median_iqr(base["age"])
        R(f"Age at presentation (years): {miqr_txt(base['age'])}")
        R.key("age_median", m["median"]); R.key("age_q1", m["q1"]); R.key("age_q3", m["q3"]); R.key("age_n", m["n"])
    if "sex" in base:
        sx = base["sex"].astype("string").str.strip().str.upper()
        known = sx.isin(["F", "M", "FEMALE", "MALE"]).fillna(False)
        fem = int((known & sx.str.startswith("F").fillna(False)).sum())
        R(f"Female: {fmt(fem, int(known.sum()))}  (sex blank/other for {len(base) - int(known.sum())})")
        R(f"Female using all eligible patients as denominator: {fem}/{len(base)} ({100 * fem / len(base):.1f}%)")
        R.key("female_k", fem); R.key("sex_known_n", int(known.sum()))
    if "country" in base:
        vc = base["country"].fillna("(blank)").value_counts()
        R("Country of residence:"); R(vc.to_string())
        R.key("n_countries", int(base["country"].dropna().nunique()))
    site_col = next((c for c in ["redcap_data_access_group", "site", "institution"] if c in base), None)
    if site_col:
        vc = base[site_col].fillna("(blank)").value_counts()
        R(f"Institution ({site_col}):"); R(vc.to_string())
        R.key("n_institutions", int(base[site_col].dropna().nunique()))
    else:
        R("Institution: no data-access-group/site column in this export -> report the number of sites manually.")
        R.key("n_institutions", None)
    if "physpresent_dt" in base:
        yr = pd.to_datetime(base["physpresent_dt"], errors="coerce").dt.year
        R(f"Year of initial presentation: {int(yr.min()) if yr.notna().any() else 'NA'}-"
          f"{int(yr.max()) if yr.notna().any() else 'NA'} (date recorded for {int(yr.notna().sum())}/{len(base)})")
        R.key("year_min", None if yr.isna().all() else int(yr.min()))
        R.key("year_max", None if yr.isna().all() else int(yr.max()))

    R.section("PRESENTATION")
    m = median_iqr(base["priorsymp"])
    R(f"Months of symptoms before initial presentation (priorsymp): {miqr_txt(base['priorsymp'])}")
    R(f"  priorsymp blank for {len(base) - m['n']} of {len(base)} eligible patients")
    R.key("priorsymp_median", m["median"]); R.key("priorsymp_q1", m["q1"]); R.key("priorsymp_q3", m["q3"])
    R.key("priorsymp_n", m["n"])
    ph = num(base["phys"]).map(PHYS).fillna("(blank)")
    t = ph.value_counts().rename_axis("Initial physician").reset_index(name="Patients")
    t["% of eligible"] = (100 * t["Patients"] / len(base)).round(1)
    R("\nSpecialty of the initial physician (phys):"); R.table(t)
    R.table_csv(t, "initial_physician")

    R.section("IMAGING")
    im = d[d["redcap_repeat_instrument"].eq("imaging")].copy()
    if "im_type" not in im or im.empty:
        R("No imaging instrument rows / im_type column in this export.")
    else:
        for label, sub in [("Eligible patients (used in abstract)", im[im.record_id.isin(base.record_id)]),
                           ("All records in export (reference only)", im)]:
            ty = num(sub["im_type"])
            typed = ty.isin(list(IM))
            R(f"\n{label}: imaging rows {len(sub)}; with modality recorded {int(typed.sum())}; "
              f"patients with >=1 imaging study {sub.record_id.nunique()}")
            rows = []
            for code, name in IM.items():
                k = int(ty.eq(code).sum())
                rows.append({"Modality": name, "Studies": k,
                             "% of studies with modality": round(100 * k / typed.sum(), 1) if typed.sum() else np.nan,
                             "Patients with >=1": int(sub.loc[ty.eq(code), "record_id"].nunique())})
            tt = pd.DataFrame(rows)
            R.table(tt)
            if label.startswith("Eligible"):
                R.table_csv(tt, "imaging_by_modality")
                R.key("imaging_rows", len(sub)); R.key("imaging_typed", int(typed.sum()))
                R.key("imaging_patients", int(sub.record_id.nunique()))
                for code in IM:
                    R.key(f"imaging_{IM_KEY[code]}", int(ty.eq(code).sum()))
    R.finish()


if __name__ == "__main__":
    main()
