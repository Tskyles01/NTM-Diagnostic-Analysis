r"""
DATA-QUALITY CHECK: finds negative time intervals, impossible values and internal contradictions
in the REDCap export so they can be checked against the chart.

OUTPUT  results/patient_level/data_quality_flags.txt
  * Lists record_id (and REDCap repeat instance where relevant) for every flag.
  * NO dates, names, free text or other identifiers are written: intervals are shown in days,
    and out-of-range dates are shown by YEAR only.
  * results/patient_level/ is blocked by .gitignore, so this file is NEVER uploaded to GitHub
    (record IDs are a link to patient data and should stay private).
  * This script only REPORTS. It never changes the data or any analysis.

Run:  py scripts\s98_data_quality_check.py      (or via run_all.py)
"""
from datetime import date
import numpy as np
import pandas as pd
from common import load_raw, num, PATIENT_DIR, find_data_file

STUDY_START_YEAR = 1995      # dates before this are flagged
EXTREME_DAYS = 365           # first physician -> ENT/ID longer than this is flagged
LATE_DAYS = 3652             # any dated event > 10 years after initial presentation is flagged
PRIORSYMP_MAX = 24           # codebook maximum (months)
TIME_RES_MAX = 120           # months; flagged as implausible above this
DATE_COLS = ["birth_dt", "physpresent_dt", "idpresent_dt", "pe_dt", "cbc_dt", "crp_dt", "quant_dt",
             "ppd_dt", "im_dt", "int_dt", "recfup_dt"]
REPEAT_DATES = {"physical_exam": "pe_dt", "interventionsmanagement": "int_dt", "imaging": "im_dt"}
BASE_DATES = ["idpresent_dt", "cbc_dt", "crp_dt", "quant_dt", "ppd_dt", "recfup_dt"]

FLAGS = []   # (category, check, record_id, instance, detail)


def flag(cat, check, rid, detail="", inst=None):
    inst = "" if inst is None or pd.isna(inst) else int(inst)
    FLAGS.append((cat, check, str(rid), inst, detail))


def col(df, c):
    return df[c] if c in df else pd.Series(np.nan, index=df.index)


def main():
    d = load_raw()
    today = pd.Timestamp(date.today())
    for c in DATE_COLS:
        if c in d:
            d[c + "_t"] = pd.to_datetime(d[c], errors="coerce")

    base_all = d[d.redcap_repeat_instrument.isna()]
    # ---------------------------------------------------------------- structure
    for rid, n in base_all.record_id.value_counts().items():
        if n > 1:
            flag("A. Structure", "Duplicate non-repeating row for one record", rid, f"{n} rows")
    for rid in sorted(set(d.record_id) - set(base_all.record_id)):
        flag("A. Structure", "Repeating rows but no main (non-repeating) row", rid)
    base = base_all.drop_duplicates("record_id").set_index("record_id")
    excluded = set(base.index[num(col(base, "inclusion_criteria___10")).eq(1)])
    pres = base["physpresent_dt_t"] if "physpresent_dt_t" in base else pd.Series(pd.NaT, index=base.index)

    # ---------------------------------------------------------------- inclusion criteria
    inc = [c for c in base if c.startswith("inclusion_criteria___") and c != "inclusion_criteria___10"]
    if inc:
        ninc = base[inc].apply(num).fillna(0).sum(axis=1)
        none_chk = num(col(base, "inclusion_criteria___10")).eq(1)
        for rid in base.index[ninc.eq(0) & ~none_chk]:
            flag("B. Inclusion", "No inclusion criterion checked (patient is still analyzed)", rid)
        for rid in base.index[ninc.gt(0) & none_chk]:
            flag("B. Inclusion", "'None of the above' checked together with another criterion (patient excluded)", rid)

    # ---------------------------------------------------------------- dates: impossible / out of range
    for c in DATE_COLS:
        if c not in d:
            continue
        raw, t = d[c], d[c + "_t"]
        bad = raw.notna() & t.isna()
        for _, r in d[bad].iterrows():
            flag("C. Dates", f"{c}: not a valid date", r.record_id, "", r.redcap_repeat_instance)
        for _, r in d[t.gt(today)].iterrows():
            flag("C. Dates", f"{c}: date in the future", r.record_id, f"year {r[c + '_t'].year}", r.redcap_repeat_instance)
        if c != "birth_dt":
            for _, r in d[t.dt.year.lt(STUDY_START_YEAR)].iterrows():
                flag("C. Dates", f"{c}: before {STUDY_START_YEAR}", r.record_id, f"year {r[c + '_t'].year}",
                     r.redcap_repeat_instance)
    for rid in base.index[pres.isna()]:
        if rid not in excluded:
            flag("C. Dates", "physpresent_dt (initial presentation) missing", rid)

    # ---------------------------------------------------------------- events BEFORE initial presentation / birth, or very late
    def rel_checks(rows, dcol, label):
        p = rows.record_id.map(pres)
        days = (rows[dcol + "_t"] - p).dt.days
        for (_, r), dd in zip(rows.iterrows(), days):
            if pd.isna(dd):
                continue
            if dd < 0:
                flag("D. Negative intervals", f"{label} BEFORE initial presentation", r.record_id, f"{int(dd)} days",
                     r.redcap_repeat_instance)
            elif dd > LATE_DAYS:
                flag("E. Extreme intervals", f"{label} > 10 years after initial presentation", r.record_id,
                     f"+{int(dd)} days", r.redcap_repeat_instance)
    for inst, dcol in REPEAT_DATES.items():
        if dcol in d:
            rel_checks(d[d.redcap_repeat_instrument.eq(inst)], dcol, f"{dcol} ({inst})")
    b2 = base.reset_index()
    for dcol in BASE_DATES:
        if dcol in d:
            rel_checks(b2, dcol, dcol)
    if "birth_dt_t" in d:
        bd = base["birth_dt_t"]
        for c in DATE_COLS:
            if c == "birth_dt" or c not in d:
                continue
            days = (d[c + "_t"] - d.record_id.map(bd)).dt.days
            for _, r in d[days.lt(0)].iterrows():
                flag("D. Negative intervals", f"{c} BEFORE date of birth", r.record_id, "", r.redcap_repeat_instance)

    # ---------------------------------------------------------------- delay to specialist (same rule as s06)
    pe = d[d.redcap_repeat_instrument.eq("physical_exam")]
    ent = pe[num(pe.pe_phys).eq(1)].groupby("record_id")["pe_dt_t"].min()
    idd = base["idpresent_dt_t"] if "idpresent_dt_t" in base else pd.Series(pd.NaT, index=base.index)
    ent = ent.reindex(base.index)
    first_spec = pd.concat([idd, ent], axis=1).min(axis=1)
    delay = (first_spec - pres).dt.days
    phys = num(col(base, "phys"))
    for rid in base.index:
        if rid in excluded or phys.get(rid) == 1:
            continue
        dl = delay.get(rid)
        if pd.notna(dl) and dl < 0:
            src = []
            if pd.notna(idd.get(rid)) and (idd[rid] - pres[rid]).days < 0:
                src.append(f"ID visit {(idd[rid] - pres[rid]).days} d")
            if pd.notna(ent.get(rid)) and (ent[rid] - pres[rid]).days < 0:
                src.append(f"first ENT exam {(ent[rid] - pres[rid]).days} d")
            flag("D. Negative intervals", "Delay to specialist NEGATIVE (excluded from s06)", rid,
                 f"{int(dl)} days; " + ", ".join(src))
        elif pd.notna(dl) and dl > EXTREME_DAYS:
            flag("E. Extreme intervals", f"Delay to specialist > {EXTREME_DAYS} days (used in s06)", rid, f"{int(dl)} days")
        elif pd.isna(dl) and pd.notna(pres.get(rid)):
            flag("F. Missing key data", "No dated ENT exam or ID visit (excluded from s06 delay)", rid)
    for rid in base.index[phys.isna()]:
        if rid not in excluded:
            flag("F. Missing key data", "phys (initial physician) blank", rid)
    for rid in base.index[phys.eq(1)]:
        if rid not in excluded and rid not in set(pe.loc[num(pe.pe_phys).eq(1), "record_id"]):
            flag("G. Contradictions", "Initial physician = ENT but no physical exam by ENT recorded", rid)

    # ---------------------------------------------------------------- numeric ranges
    age = num(col(base, "age"))
    for rid, v in age.items():
        if rid in excluded:
            continue
        if pd.isna(v):
            flag("F. Missing key data", "age blank", rid)
        elif v < 0 or v >= 18:
            flag("H. Out-of-range values", "age < 0 or >= 18 (pediatric study)", rid, f"age {v:g}")
    if "birth_dt_t" in base:
        calc = (pres - base["birth_dt_t"]).dt.days / 365.25
        for rid in base.index:
            if pd.notna(calc.get(rid)) and pd.notna(age.get(rid)) and abs(calc[rid] - age[rid]) >= 1.5:
                flag("G. Contradictions", "age field disagrees with birth date -> presentation date", rid,
                     f"age field {age[rid]:g} vs calculated {calc[rid]:.1f}")
    for c, mx, unit in [("priorsymp", PRIORSYMP_MAX, "months"), ("time_res", TIME_RES_MAX, "months")]:
        v = num(col(base, c))
        for rid, x in v.items():
            if pd.notna(x) and (x < 0 or x > mx):
                flag("H. Out-of-range values", f"{c} < 0 or > {mx} {unit}", rid, f"{x:g} {unit}")
    for c in ["ppd", "quant_gold"]:
        v = num(col(base, c))
        for rid, x in v.items():
            if pd.notna(x) and x not in (0, 1, 9):
                flag("H. Out-of-range values", f"{c} not 0/1/9", rid, f"value {x:g}")
    sx = col(base, "sex")
    for rid, x in sx.items():
        if rid not in excluded and (pd.isna(x) or str(x).strip().upper() not in ("F", "M")):
            flag("F. Missing key data", "sex blank or not F/M", rid)

    # ---------------------------------------------------------------- follow-up / outcome contradictions
    fu = num(col(base, "followup"))
    comp = base[[c for c in base if c.startswith("comp___")]].apply(num)
    anycomp = comp.eq(1).any(axis=1) if comp.shape[1] else pd.Series(False, index=base.index)
    pdz = num(col(base, "persistent_disease"))
    tres = num(col(base, "time_res"))
    for rid in base.index:
        if rid in excluded:
            continue
        if fu.get(rid) != 1 and anycomp.get(rid):
            flag("G. Contradictions", "Complication checked but followup is not 'yes' (complication ignored in analyses)", rid)
        if fu.get(rid) != 1 and pd.notna(pdz.get(rid)):
            flag("G. Contradictions", "persistent_disease filled but followup is not 'yes' (ignored in analyses)", rid)
        if pd.isna(fu.get(rid)):
            flag("F. Missing key data", "followup blank", rid)
        if fu.get(rid) == 1 and pd.isna(tres.get(rid)):
            flag("F. Missing key data", "followup = yes but time_res blank", rid)

    # ---------------------------------------------------------------- interventions
    iv = d[d.redcap_repeat_instrument.eq("interventionsmanagement")]
    it = num(iv.int_type)
    for _, r in iv[it.isna()].iterrows():
        flag("F. Missing key data", "Intervention row with int_type blank", r.record_id, "", r.redcap_repeat_instance)
    for _, r in iv[it.notna() & ~it.isin([1, 2, 3, 4])].iterrows():
        flag("H. Out-of-range values", "int_type not 1-4", r.record_id, "", r.redcap_repeat_instance)
    for _, r in iv[it.isin([3, 4]) & iv["int_dt_t"].isna()].iterrows():
        flag("F. Missing key data", "Procedure (int_type 3/4) with no int_dt", r.record_id, "", r.redcap_repeat_instance)
    for _, r in iv[it.eq(3) & num(col(iv, "int_inexc_type")).isna()].iterrows():
        flag("F. Missing key data", "int_type 3 with int_inexc_type blank (procedure type unknown)", r.record_id, "",
             r.redcap_repeat_instance)
    for _, r in iv[it.notna() & num(col(iv, "txfail")).isna()].iterrows():
        flag("F. Missing key data", "Intervention with txfail blank", r.record_id, f"int_type {int(num(r.int_type))}",
             r.redcap_repeat_instance)
    tf, tfd = num(col(iv, "txfail")), num(col(iv, "txfail_done"))
    for _, r in iv[tf.eq(1) & tfd.isna()].iterrows():
        flag("F. Missing key data", "txfail = 1 but txfail_done blank", r.record_id, "", r.redcap_repeat_instance)
    for _, r in iv[tf.eq(0) & tfd.notna()].iterrows():
        flag("G. Contradictions", "txfail = 0 but txfail_done filled", r.record_id, "", r.redcap_repeat_instance)
    # same-day duplicate interventions of the same type
    dup = iv[it.notna() & iv["int_dt_t"].notna()]
    for (rid, _, ty), g in dup.groupby(["record_id", "int_dt_t", "int_type"]):
        if len(g) > 1:
            flag("A. Structure", "Same intervention type twice on the same day (possible duplicate entry)", rid,
                 f"int_type {int(ty)}; instances " + ", ".join(str(int(x)) for x in g.redcap_repeat_instance))
    # pathology recorded without a procedure / location
    pcols = [c for c in d if c.startswith("biop_pathread_") and "___" in c]
    lcols = [c for c in d if c.startswith("biop_loc___")]
    if pcols:
        has_p = iv[pcols].apply(num).fillna(0).sum(axis=1).gt(0)
        has_l = iv[lcols].apply(num).fillna(0).sum(axis=1).gt(0) if lcols else pd.Series(False, index=iv.index)
        for _, r in iv[has_p & ~it.isin([3, 4])].iterrows():
            flag("G. Contradictions", "Pathology findings on a non-procedure intervention (int_type 1/2/blank)",
                 r.record_id, "", r.redcap_repeat_instance)
        for _, r in iv[has_p & it.isin([3, 4]) & ~has_l].iterrows():
            flag("F. Missing key data", "Pathology findings but no biop_loc (excluded from 04_afb_pathology)",
                 r.record_id, "", r.redcap_repeat_instance)
    cult = num(col(base, "inclusion_criteria___1")).eq(1)
    mb_ids = set(iv.loc[num(col(iv, "biop_mbculture")).eq(1), "record_id"])
    for rid in base.index[cult]:
        if rid not in mb_ids and rid not in excluded:
            flag("G. Contradictions", "Positive-culture inclusion criterion but no intervention with biop_mbculture = 1", rid)

    # ---------------------------------------------------------------- imaging / exams
    im = d[d.redcap_repeat_instrument.eq("imaging")]
    for _, r in im[num(col(im, "im_type")).isna()].iterrows():
        flag("F. Missing key data", "Imaging row with im_type blank (not counted by modality)", r.record_id, "",
             r.redcap_repeat_instance)
    for _, r in pe[pe["pe_dt_t"].isna()].iterrows():
        flag("F. Missing key data", "Physical exam with no pe_dt", r.record_id, "", r.redcap_repeat_instance)

    # ---------------------------------------------------------------- write report
    f = pd.DataFrame(FLAGS, columns=["category", "check", "record_id", "instance", "detail"])
    f["excluded"] = f.record_id.isin(excluded)
    # natural sort of record IDs such as 6224-9 < 6224-10
    f["_k"] = f.record_id.map(lambda x: tuple(int(t) if t.isdigit() else t for t in str(x).replace("-", " ").split()))
    f["_i"] = pd.to_numeric(f.instance, errors="coerce").fillna(0)
    f = f.sort_values(["category", "check", "_k", "_i"]).drop(columns=["_k", "_i"])
    bar = "=" * 100
    L = [bar, "DATA-QUALITY FLAGS  -  PRIVATE: contains record IDs. Never upload or share outside the study team.", bar,
         f"Data file: {find_data_file().name}    Run date: {date.today().isoformat()}",
         "Only record_id and REDCap repeat instance are given. Intervals are in days; dates are shown by year only.",
         "A flag means 'check the chart', not 'wrong'. This script changes nothing in the data or the analyses.",
         "[excl] = patient excluded from all analyses ('None of the above').", "",
         "SUMMARY", "-" * 100]
    summ = f.groupby(["category", "check"]).agg(flags=("record_id", "size"), patients=("record_id", "nunique")).reset_index()
    L += [summ.to_string(index=False) if len(summ) else "No flags.", "",
          f"Total flags: {len(f)}; patients with >= 1 flag: {f.record_id.nunique()} of {len(base)}", ""]
    for (cat, chk), g in f.groupby(["category", "check"], sort=False):
        L += [bar, f"{cat} | {chk}  ({len(g)} flags, {g.record_id.nunique()} patients)", "-" * 100]
        for r in g.itertuples():
            L.append(f"  record_id {r.record_id:>6}" + (f"  instance {r.instance:>3}" if r.instance != "" else " " * 15)
                     + (f"  {r.detail}" if r.detail else "") + ("  [excl]" if r.excluded else ""))
        L.append("")
    L += [bar, "PATIENTS WITH THE MOST FLAGS (top 25)", "-" * 100]
    top = f.groupby("record_id").agg(flags=("check", "size"), checks=("check", "nunique")).sort_values("flags", ascending=False).head(25)
    L += [top.reset_index().to_string(index=False) if len(top) else "None"]
    PATIENT_DIR.mkdir(parents=True, exist_ok=True)
    out = PATIENT_DIR / "data_quality_flags.txt"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:12 + len(summ) + 4]))
    print(f"\nFull list saved (PRIVATE, not uploaded): {out}")


if __name__ == "__main__":
    main()
