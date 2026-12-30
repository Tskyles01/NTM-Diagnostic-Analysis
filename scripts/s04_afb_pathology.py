"""
Ported from original script 04_afb_stain_all_ntm.py (same logic).
QUESTION
  How often does pathology show AFB and/or necrotizing granulomas in children with NTM?
POPULATION
  ALL eligible patients (everyone except "None of the above", inclusion_criteria___10 = 1).
  Culture/PCR confirmation is NOT required. Lab-confirmed (culture criterion inclusion_criteria___1 and/or a
  positive NTM result in biop_pcr_results on an intervention instance) vs clinical/other is a subgroup only.
BIOPSY OR EXCISION = >= 1 intervention instance with int_type 3 or 4.
  NOTE: int_type 3 includes I&D, I&C, FNA, incisional/excisional/core biopsy and selective neck dissection;
  int_type 4 = complete excision. So this count is "any tissue procedure", not only diagnostic biopsy.
PATHOLOGY READ AVAILABLE = an intervention instance with int_type 3 or 4 AND any biop_loc___* = 1 AND at least
  one biop_pathread_*___* box checked. Patients are counted once (any qualifying instance).
AFB+ = any biop_pathread_<level>___4 = 1. Necrotizing granulomas = any biop_pathread_<level>___1 = 1
  (levels: lvl1a lvl1b lvl2a lvl2b lvl3 lvl4 lvl5a lvl5b lvl6 pot pph smg oth).
  An unchecked AFB box means AFB was not reported positive; it does not prove a negative stain.
  Because the population includes patients without lab confirmation, the overall AFB figure is
  "% AFB positive", not true sensitivity; sensitivity applies to the lab-confirmed subgroup only.
AFB vs CULTURE (text only): culture positive = culture criterion checked; culture negative = criterion not
  checked AND biop_mbculture = 1 on a biopsy/excision; otherwise unknown. In the clinical/other subgroup
  everyone with known culture is culture-negative by definition, so rely on the lab-confirmed row.
"""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact
from common import (Report, load_raw_text, require, eligible_patients, ntm_confirmation, num, cp_ci, fmt,
                    two_by_two, agreement)

NEEDED = ["record_id", "redcap_repeat_instrument", "int_type", "biop_mbculture",
          "inclusion_criteria___1", "inclusion_criteria___10", "biop_pcr_results"]
LOC_RE = re.compile(r"^biop_loc___\d+$")
PATH_RE = re.compile(r"^biop_pathread_(lvl1a|lvl1b|lvl2a|lvl2b|lvl3|lvl4|lvl5a|lvl5b|lvl6|pot|pph|smg|oth)___(\d+)$")
G_LAB, G_CLIN = "Lab-confirmed", "Clinical / other"
SRC_ORDER = ["Culture + PCR", "Culture only", "PCR only", "Neither (clinical / other)"]


def main():
    R = Report("04_afb_pathology", "AFB staining and necrotizing granulomas on pathology (all NTM patients)",
               "fig0_cohort_flow, fig1_afb_and_necrotizing, fig2_afb_by_identification_source",
               "s04_afb_pathology.py", __doc__)
    raw = load_raw_text()
    require(raw, NEEDED)
    loc_cols = [c for c in raw.columns if LOC_RE.match(c)]
    path_cols = [c for c in raw.columns if PATH_RE.match(c)]
    if not loc_cols or not path_cols:
        raise SystemExit("Missing biop_loc___* / biop_pathread_*___* columns (use the RAW-coded export).")
    base, n_rec, n_excl = eligible_patients(raw)
    a, audit = ntm_confirmation(raw, base, instrument="interventionsmanagement",
                                neither_label="Neither (clinical / other)")

    rep = raw[raw["redcap_repeat_instrument"].eq("interventionsmanagement")].copy()
    n0 = lambda cols: rep[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    afb_cols = [c for c in path_cols if PATH_RE.match(c).group(2) == "4"]
    nec_cols = [c for c in path_cols if PATH_RE.match(c).group(2) == "1"]
    rep["is_34"] = num(rep["int_type"]).isin([3, 4])
    rep["has_loc"] = n0(loc_cols).sum(axis=1) > 0
    rep["has_path"] = n0(path_cols).sum(axis=1) > 0
    rep["afb"] = n0(afb_cols).sum(axis=1) > 0
    rep["nec"] = n0(nec_cols).sum(axis=1) > 0
    rep["mb_done"] = num(rep["biop_mbculture"]) == 1
    proc = rep[rep.is_34]
    elig = rep[rep.is_34 & rep.has_loc & rep.has_path]
    pid = lambda s: set(s.record_id)
    a["had_biopsy_or_excision"] = a.record_id.isin(pid(proc)).astype(int)
    a["biopsy_with_location"] = a.record_id.isin(pid(proc[proc.has_loc])).astype(int)
    a["pathology_read"] = a.record_id.isin(pid(elig)).astype(int)
    a["afb_pos"] = a.record_id.isin(pid(elig[elig.afb])).astype(int)
    a["nec_gran"] = a.record_id.isin(pid(elig[elig.nec])).astype(int)
    a["mb_culture_done"] = a.record_id.isin(pid(proc[proc.mb_done])).astype(int)
    a["group"] = np.where(a.confirmed_ntm == 1, G_LAB, G_CLIN)
    a["culture_res"] = np.select([a.culture_criterion == 1, (a.culture_criterion == 0) & (a.mb_culture_done == 1)],
                                 [1, 0], default=-1)
    a["culture_res"] = a.culture_res.where(a.culture_res >= 0)
    a["afb_res"] = a.afb_pos.where(a.pathology_read == 1)

    P = a[a.pathology_read == 1]
    n, k_afb, k_nec = len(P), int(P.afb_pos.sum()), int(P.nec_gran.sum())
    k_both = int(((P.afb_pos == 1) & (P.nec_gran == 1)).sum())
    k_either = int(((P.afb_pos == 1) | (P.nec_gran == 1)).sum())
    Lb, Cl = P[P.group == G_LAB], P[P.group == G_CLIN]
    flow = [("Patients in export (one row each)", n_rec),
            ('Excluded: "None of the above" inclusion criterion', n_excl),
            ("ALL NTM patients analyzed (culture/PCR NOT required)", len(a)),
            ("  of which lab-confirmed (culture criterion and/or positive PCR)", int((a.group == G_LAB).sum())),
            ("  of which clinical / other (neither)", int((a.group == G_CLIN).sum())),
            ("Had a biopsy or excision (int_type 3 or 4)", int(a.had_biopsy_or_excision.sum())),
            ("  with a node location (biop_loc checked)", int(a.biopsy_with_location.sum())),
            ("  PATHOLOGY READ AVAILABLE (primary population)", n),
            ("    lab-confirmed", len(Lb)),
            ("    clinical / other", len(Cl)),
            ("  biopsy with location but NO biop_pathread fields checked (excluded)",
             int(((a.biopsy_with_location == 1) & (a.pathology_read == 0)).sum())),
            ("No biopsy/excision with node location = no pathology report (excluded)",
             int((a.biopsy_with_location == 0).sum()))]
    R.section("COHORT FLOW (fig0_cohort_flow)")
    R.table(pd.DataFrame(flow, columns=["Step", "n"]))
    R(f"\nBiopsy or excision (any int_type 3 or 4): {fmt(int(a.had_biopsy_or_excision.sum()), len(a))}")

    R.section("PRIMARY: AFB AND NECROTIZING GRANULOMAS AMONG PATIENTS WITH A PATHOLOGY READ (fig1)")
    R(f"AFB positive:                       {fmt(k_afb, n)}")
    R(f"Necrotizing granulomas:             {fmt(k_nec, n)}")
    R(f"AFB and necrotizing granulomas:     {fmt(k_both, n)}")
    R(f"AFB and/or necrotizing granulomas:  {fmt(k_either, n)}")
    groups = [("All NTM (primary)", P), ("Lab-confirmed (culture and/or PCR)", Lb), ("Clinical / other", Cl)]
    rows = []
    for gname, sub in groups:
        for m, col in [("AFB positive", "afb_pos"), ("Necrotizing granulomas", "nec_gran")]:
            nn, kk = len(sub), int(sub[col].sum())
            lo, hi = cp_ci(kk, nn)
            rows.append(dict(group=gname, measure=m, k=kk, n=nn, percent=100 * kk / nn if nn else np.nan,
                             ci_low=lo, ci_high=hi))
    res = pd.DataFrame(rows)
    R("\nBy subgroup (numbers in fig1):")
    R.table(res.round(1))
    R.table_csv(res, "afb_and_necrotizing_by_group")

    def fisher(col):
        if not (len(Lb) and len(Cl)):
            return np.nan
        return fisher_exact([[int(Lb[col].sum()), int((1 - Lb[col]).sum())],
                             [int(Cl[col].sum()), int((1 - Cl[col]).sum())]])[1]
    p_afb, p_nec = fisher("afb_pos"), fisher("nec_gran")
    R(f"\nLab-confirmed vs clinical/other (Fisher exact): AFB p={p_afb:.3g}; necrotizing granulomas p={p_nec:.3g}")

    R.section("AFB POSITIVE BY HOW THE NTM PATIENT WAS IDENTIFIED (fig2)")
    by_src = []
    for s in SRC_ORDER:
        sub = P[P.source == s]
        kk = int(sub.afb_pos.sum())
        lo, hi = cp_ci(kk, len(sub))
        by_src.append(dict(source=s, n=len(sub), afb_pos=kk, afb_not_reported=len(sub) - kk,
                           percent=round(100 * kk / len(sub), 1) if len(sub) else np.nan,
                           ci_low=round(lo, 1), ci_high=round(hi, 1)))
    by_src = pd.DataFrame(by_src)
    R.table(by_src)
    R.table_csv(by_src, "afb_by_identification_source")

    R.section("AFB STAIN vs MYCOBACTERIAL CULTURE (text only; exact McNemar)")
    for label, sub in [("All NTM with pathology read", P), ("Lab-confirmed with pathology read", Lb),
                       ("Clinical / other with pathology read", Cl)]:
        pair = sub[sub.afb_res.notna() & sub.culture_res.notna()]
        t = two_by_two(pair.afb_res, pair.culture_res, labels=(0, 1))
        r = agreement(t)
        R(f"{label}: n={r['n_pairs']}")
        if r["n_pairs"]:
            R(f"  AFB neg/culture pos={r['discordant_Aneg_Bpos']}; AFB pos/culture neg={r['discordant_Apos_Bneg']}; "
              f"% agreement {100 * r['percent_agreement']:.1f}; exact McNemar p={r['mcnemar_exact_p']:.3g}")
    R("Only the lab-confirmed row is interpretable (see DEFINITIONS).")
    R.patient_csv(audit, "pcr_text_classification_audit")

    # ---- Figure 0: cohort flow
    fl = flow[2:]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(range(len(fl)), [v for _, v in fl], color="#2b6cb0")
    for i, (_, v) in enumerate(fl):
        ax.text(v, i, f" {v}", va="center")
    ax.set_yticks(range(len(fl)), [s.strip()[:72] for s, _ in fl], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("Patients"); ax.set_title("Cohort flow: all NTM patients to pathology read")
    R.save_fig(fig, "fig0_cohort_flow.png")

    # ---- Figure 1: AFB + necrotizing, overall and by subgroup
    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(3); w = 0.38
    for off, m, colr, lab in [(-w / 2, "AFB positive", "#2b6cb0", "AFB +"),
                              (w / 2, "Necrotizing granulomas", "#c05621", "Necrotizing granulomas")]:
        dd = res[res.measure == m].reset_index(drop=True)
        y = dd.percent.fillna(0).values
        ax.bar(x + off, y, w, color=colr, label=lab)
        ax.errorbar(x + off, y, yerr=[y - dd.ci_low.fillna(0).values, dd.ci_high.fillna(0).values - y],
                    fmt="none", color="black", capsize=5)
        for xi, hi_, kk, nn in zip(x + off, dd.ci_high.fillna(0).values, dd.k, dd.n):
            ax.text(xi, min(hi_ + 2, 99), f"{kk}/{nn}", ha="center", fontsize=8)
    ax.set_xticks(x, ["All NTM\n(primary)", "Lab-confirmed\n(culture and/or PCR)", "Clinical / other"])
    ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("% of patients with a pathology read"); ax.legend(loc="upper center", ncol=2)
    t = f"Pathology findings among NTM patients with a pathology read (n={n}; exact 95% CI)"
    if not np.isnan(p_afb):
        t += f"\nLab vs clinical Fisher p: AFB {p_afb:.3g}; necrotizing {p_nec:.3g}"
    ax.set_title(t, fontsize=10)
    R.save_fig(fig, "fig1_afb_and_necrotizing.png")

    # ---- Figure 2: AFB by identification source
    dist = by_src.set_index("source")[["afb_not_reported", "afb_pos"]]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    left = np.zeros(len(dist))
    for col, colr, lab in [("afb_not_reported", "#a0aec0", "AFB not reported"), ("afb_pos", "#c05621", "AFB positive")]:
        bars = ax.barh(dist.index, dist[col].values, left=left, color=colr, label=lab)
        for rect, v, l_ in zip(bars, dist[col].values, left):
            if v > 0:
                ax.text(l_ + v / 2, rect.get_y() + rect.get_height() / 2, str(v), ha="center", va="center")
        left += dist[col].values
    ax.invert_yaxis(); ax.set_xlabel("NTM patients with pathology read")
    ax.set_title("AFB stain result by how the NTM patient was identified"); ax.legend(loc="lower right")
    R.save_fig(fig, "fig2_afb_by_identification_source.png")

    for k_, v_ in dict(n_analyzed=len(a), biopsy_excision_k=int(a.had_biopsy_or_excision.sum()),
                       n_lab_confirmed=int((a.group == G_LAB).sum()), path_n=n, afb_k=k_afb, nec_k=k_nec,
                       both_k=k_both, either_k=k_either, lab_path_n=len(Lb), lab_afb_k=int(Lb.afb_pos.sum()),
                       lab_nec_k=int(Lb.nec_gran.sum()), clin_path_n=len(Cl), clin_afb_k=int(Cl.afb_pos.sum()),
                       p_afb_lab_vs_clin=p_afb, p_nec_lab_vs_clin=p_nec).items():
        R.key(k_, v_)
    R("\nOnly patients with a biopsy/excision and a pathology read are included, so results do not apply to")
    R("patients managed without tissue. Clinical/other patients have no lab confirmation; some may not be true NTM.")
    R.finish()


if __name__ == "__main__":
    main()
