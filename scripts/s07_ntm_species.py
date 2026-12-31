"""
NTM SPECIES IDENTIFIED (culture and/or PCR)

PATIENTS
  Eligible = all patients except "None of the above" (inclusion_criteria___10 = 1). Same rule as every script.
SOURCE FIELDS (free text, any intervention instance)
  biop_culture_results ("Culture results") and biop_pcr_results ("Was [PCR] + for anything").
SPECIES RULES (case-insensitive text matching; one entry can name more than one organism)
  Entries starting with "No" / "Negative" are negative and never assigned a species
  (e.g. "No (negative for TB and MAC)").
  M. avium complex (MAC) = avium, avian, intracellulare, MAC, hominissuis, marseillense (a MAC member).
  Other species are named individually: haemophilum, abscessus/chelonae complex, fortuitum, scrofulaceum,
  szulgai, celatum, kansasii, marinum, xenopi, malmoense, lentiflavum, simiae, gordonae.
  "NTM, species not reported" = positive for mycobacteria / atypical mycobacteria with no species named.
  AFB stain results alone ("acid fast bacilli", "AFB positive") are NOT counted as a species identification.
  Non-mycobacterial organisms (e.g. Staphylococcus) are ignored.
COUNTING
  A species counts once per patient, whether found by culture, PCR, or both, on any instance.
  Denominator = eligible patients with >= 1 NTM identified in the text (species named or not).
  Percentages can sum to > 100% if a patient had more than one species.
  Text mentioning mycobacteria that matched no rule is listed in results/patient_level (never in this file).
"""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import Report, load_raw_text, require, eligible_patients, num, cp_ci, fmt, NEG_START

SPECIES = [  # (label, regex) - order = display order for ties
    ("M. avium complex (MAC)", r"avium|avian|intracellulare|\bmac\b|hominissuis|marseillense"),
    ("M. haemophilum", r"ha?emophil|hemaphil"),
    ("M. abscessus / chelonae complex", r"abscessus|chelonae"),
    ("M. fortuitum", r"fortuitum"),
    ("M. scrofulaceum", r"scrofulaceum"),
    ("M. szulgai", r"szulgai"),
    ("M. celatum", r"celatum"),
    ("M. kansasii", r"kansasii"),
    ("M. marinum", r"marinum"),
    ("M. xenopi", r"xenopi"),
    ("M. malmoense", r"malmoense"),
    ("M. lentiflavum", r"lentiflavum"),
    ("M. simiae", r"simiae"),
    ("M. gordonae", r"gordonae"),
]
UNSPEC = re.compile(r"positive for mycobacteri|\+\s*for atypical|positive for atypical", re.I)
MYCO_WORD = re.compile(r"mycobac|\bntm\b|atypical", re.I)
NOT_SPECIES = "NTM, species not reported"


def classify(txt):
    """List of species labels found in one free-text entry ([] if none)."""
    if pd.isna(txt) or not str(txt).strip():
        return []
    t = str(txt).strip()
    if NEG_START.search(t):
        return []
    found = [lab for lab, rx in SPECIES if re.search(rx, t, re.I)]
    if not found and UNSPEC.search(t):
        found = [NOT_SPECIES]
    return found


def main():
    R = Report("07_ntm_species", "NTM species identified by culture and/or PCR", "fig1_ntm_species",
               "s07_ntm_species.py", __doc__)
    raw = load_raw_text()
    require(raw, ["record_id", "redcap_repeat_instrument", "inclusion_criteria___1", "inclusion_criteria___10",
                  "biop_culture_results", "biop_pcr_results"])
    base, n_rec, n_excl = eligible_patients(raw)
    ids = set(base.record_id)

    rep = raw[raw.redcap_repeat_instrument.notna() & raw.record_id.isin(ids)]
    rows, audit = [], []
    for src, col in [("Culture", "biop_culture_results"), ("PCR", "biop_pcr_results")]:
        sub = rep[rep[col].notna()]
        for rid, txt in zip(sub.record_id, sub[col]):
            sp = classify(txt)
            for s in sp:
                rows.append({"record_id": rid, "source": src, "species": s})
            note = ("REVIEW: mentions mycobacteria, no species matched"
                    if not sp and MYCO_WORD.search(str(txt)) and not NEG_START.search(str(txt)) else "")
            audit.append({"record_id": rid, "field": col, "text": txt, "classified_as": "; ".join(sp) or "none",
                          "note": note})
    hits = pd.DataFrame(rows, columns=["record_id", "source", "species"])
    R.patient_csv(pd.DataFrame(audit), "species_text_classification_audit")

    # one row per patient x species; keep how it was found
    ps = (hits.groupby(["record_id", "species"]).source
          .agg(lambda s: "Culture + PCR" if s.nunique() > 1 else s.iloc[0]).reset_index())
    # if a patient has a named species, drop their "not reported" row
    named = set(ps.loc[ps.species != NOT_SPECIES, "record_id"])
    ps = ps[~((ps.species == NOT_SPECIES) & ps.record_id.isin(named))]
    pts = ps.record_id.nunique()
    n_named = len(named)

    R.section("COHORT")
    R(f"Eligible patients: {len(base)} ({n_rec} records; {n_excl} excluded)")
    R(f"Eligible patients with >= 1 NTM identified in culture/PCR text: {pts}")
    R(f"  with a species named: {n_named}; NTM without species: {pts - n_named}")
    cult = num(base.inclusion_criteria___1).eq(1)
    R(f"For reference: 'Positive NTM culture' inclusion criterion checked: {int(cult.sum())}; "
      f"of these, species named in text: {len(named & set(base.loc[cult, 'record_id']))}")
    multi = int((ps[ps.species != NOT_SPECIES].groupby("record_id").size() > 1).sum())
    R(f"Patients with more than one named species: {multi}")

    R.section(f"SPECIES (fig1_ntm_species; denominator = {pts} patients with an NTM identified)")
    t = []
    for s in [lab for lab, _ in SPECIES] + [NOT_SPECIES]:
        p = ps[ps.species == s]
        if len(p) == 0:
            continue
        k = p.record_id.nunique()
        lo, hi = cp_ci(k, pts)
        t.append({"Species": s, "Patients": k, "Percent": 100 * k / pts, "95% CI low": lo, "95% CI high": hi,
                  "By culture only": int((p.source == "Culture").sum()), "By PCR only": int((p.source == "PCR").sum()),
                  "By both": int((p.source == "Culture + PCR").sum())})
    t = pd.DataFrame(t).sort_values("Patients", ascending=False, kind="stable")
    R.table(t.round(1))
    R.table_csv(t, "ntm_species")
    R("\nPercentages can sum to more than 100% because a patient can have more than one species.")

    # ---- figure
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.5 * len(t) + 1.5)))
    y = np.arange(len(t))
    named_mask = (t.Species != NOT_SPECIES).to_numpy()
    ax.barh(y, t.Percent, color=np.where(named_mask, "#2b6cb0", "#a0aec0"))
    ax.errorbar(t.Percent, y, xerr=[t.Percent - t["95% CI low"], t["95% CI high"] - t.Percent],
                fmt="none", ecolor="#303030", capsize=3, lw=1)
    for i, (k, hi) in enumerate(zip(t.Patients, t["95% CI high"])):
        ax.text(hi + 1, i, f"{k}/{pts}", va="center", fontsize=9)
    ax.set_yticks(y, labels=t.Species); ax.invert_yaxis()
    ax.set_xlim(0, 110); ax.set_xlabel("% of patients with an NTM identified (exact 95% CI)")
    ax.set_title(f"NTM species identified by culture and/or PCR (n = {pts} patients)")
    R.save_fig(fig, "fig1_ntm_species.png")

    top = t.iloc[0] if len(t) else None
    R.key("n_eligible", len(base)); R.key("species_patients_n", pts); R.key("species_named_n", n_named)
    R.key("species_multi_n", multi); R.key("culture_criterion_n", int(cult.sum()))
    if top is not None:
        R.key("top_species", top.Species); R.key("top_species_k", int(top.Patients))
    R.finish()


if __name__ == "__main__":
    main()
