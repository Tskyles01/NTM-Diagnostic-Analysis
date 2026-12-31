r"""
Builds README.md (repository front page) automatically from the latest results.

Reads ONLY shareable aggregate outputs written by the analysis scripts:
  results/<folder>/key_numbers.json      headline numbers
  results/<folder>/tables/*.csv          aggregate tables (counts only; read locally, never uploaded)
It never opens the patient data file, so README.md cannot contain identifiers.

Run:  py scripts\s101_build_readme.py      (or automatically as the last step of run_all.py)
With run_all.py --synthetic, output goes to results_synthetic/README_synthetic.md, so the real README
is never overwritten by fake numbers.

To change wording, edit the text in this script (not README.md - it is overwritten on every run).
"""
import json
import re
from datetime import date
import numpy as np
import pandas as pd
from common import ROOT, RESULTS_DIR, cp_ci, ptxt, fnum, find_data_file

SYNTHETIC = RESULTS_DIR.resolve() != (ROOT / "results").resolve()
OUT = (RESULTS_DIR / "README_synthetic.md") if SYNTHETIC else (ROOT / "README.md")
LINK_ROOT = RESULTS_DIR.relative_to(ROOT).as_posix() if RESULTS_DIR.is_relative_to(ROOT) else "results"
missing = []          # anything not found is listed at the end of the run


# ----------------------------------------------------------------------------- loaders
def keys(folder):
    p = RESULTS_DIR / folder / "key_numbers.json"
    if not p.exists():
        missing.append(f"{folder}/key_numbers.json")
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def table(folder, name):
    p = RESULTS_DIR / folder / "tables" / f"{name}.csv"
    if not p.exists():
        missing.append(f"{folder}/tables/{name}.csv")
        return pd.DataFrame()
    return pd.read_csv(p)


def g(d, k):
    v = d.get(k)
    if v is None:
        missing.append(f"key '{k}'")
    return v


# ----------------------------------------------------------------------------- formatting
def ok(*v):
    return all(x is not None and not (isinstance(x, float) and np.isnan(x)) for x in v)


def f(x, spec=".2f"):
    """Format a number, or 'NA' if missing (an empty results folder never crashes the build)."""
    return format(x, spec) if ok(x) else "NA"


def pct(k, n, nd=1):
    return f"{100 * k / n:.{nd}f}%" if ok(k, n) and n else "NA"


def kn(k, n):
    """'23/46 (50.0%)'"""
    return f"{k}/{n} ({pct(k, n)})" if ok(k, n) else "NA"


def ci(k, n):
    if not ok(k, n) or not n:
        return "NA"
    lo, hi = cp_ci(k, n)
    return f"{lo:.1f}–{hi:.1f}"


def p_(v):
    if not ok(v):
        return "p = NA"
    t = ptxt(v)
    return f"p {t[0]} {t[1:]}" if t.startswith("<") else f"p = {t}"


def miqr(m, q1, q3, unit=""):
    return f"{fnum(m)} ({fnum(q1)}–{fnum(q3)}){unit}" if ok(m, q1, q3) else "NA"


def fig(folder, name, alt, caption=""):
    p = RESULTS_DIR / folder / "figures" / name
    if not p.exists():
        missing.append(f"{folder}/figures/{name}")
        return ""
    s = f"![{alt}]({LINK_ROOT}/{folder}/figures/{name})"
    return s + (f"\n*{caption}*\n" if caption else "\n")


def link(folder, name, label):
    p = RESULTS_DIR / folder / "figures" / name
    return f"[{label}]({LINK_ROOT}/{folder}/figures/{name})" if p.exists() else None


def row_of(df, col, value):
    if df.empty or col not in df:
        return None
    r = df[df[col].astype(str).eq(value)]
    return r.iloc[0] if len(r) else None


def strength(rho):
    a = abs(rho)
    return "negligible" if a < 0.1 else "weak" if a < 0.3 else "moderate" if a < 0.5 else "strong"


# ----------------------------------------------------------------------------- load everything
F1, F2, F3, F4, F5, F6, F7 = ("01_cohort_presentation_imaging", "02_ppd", "03_quantiferon", "04_afb_pathology",
                              "05_lymph_node_distribution", "06_delay_to_specialist", "07_ntm_species")
k1, k2, k3, k4, k5, k6, k7 = (keys(x) for x in (F1, F2, F3, F4, F5, F6, F7))

# --- 01 cohort
N = g(k1, "n_eligible")
female_k, sex_n = g(k1, "female_k"), g(k1, "sex_known_n")
phys = table(F1, "initial_physician")
phys_txt = ", ".join(f"{r['Initial physician']} {r['% of eligible']:.1f}%"
                     for _, r in phys.iterrows() if r["Initial physician"] != "(blank)") if not phys.empty else "NA"
im_typed = g(k1, "imaging_typed")
im = {name: g(k1, f"imaging_{key}") for name, key in
      [("Ultrasound", "us"), ("CT", "ct"), ("Chest radiograph", "cxr"), ("MRI", "mri")]}
im_sorted = sorted(((n, v) for n, v in im.items() if ok(v)), key=lambda x: -x[1])
im_txt = ", ".join(f"{n.lower() if n not in ('CT', 'MRI') else n} ({pct(v, im_typed)})" for n, v in im_sorted)
inst = k1.get("n_institutions")

# --- 02/03 TB tests
n_conf = g(k2, "ppd_n_confirmed")
ppd_k, ppd_n = g(k2, "ppd_sens_k"), g(k2, "ppd_sens_n")
qft_k, qft_n = g(k3, "qft_sens_k"), g(k3, "qft_sens_n")
pr_n, pr_d = g(k2, "paired_all_n"), g(k2, "paired_all_discordant")
pr_pq, pr_kappa, pr_p = g(k2, "paired_all_ppdpos_qftneg"), g(k2, "paired_all_kappa"), g(k2, "paired_all_mcnemar_p")

# --- 04 pathology
bx_k, n4 = g(k4, "biopsy_excision_k"), g(k4, "n_analyzed")
pn, afb, nec, either = g(k4, "path_n"), g(k4, "afb_k"), g(k4, "nec_k"), g(k4, "either_k")
lab_n, lab_afb, lab_nec = g(k4, "lab_path_n"), g(k4, "lab_afb_k"), g(k4, "lab_nec_k")
cl_n, cl_afb = g(k4, "clin_path_n"), g(k4, "clin_afb_k")
cl_nec = (nec - lab_nec) if ok(nec, lab_nec) else None
p_afb, p_nec = g(k4, "p_afb_lab_vs_clin"), g(k4, "p_nec_lab_vs_clin")

# --- 05 node levels
tp = table(F5, "pathology_positive_levels")
te = table(F5, "first_exam_levels")
ta = table(F5, "first_exam_appearance")


def top(df, label_col, n=3):
    if df.empty or "Percent" not in df:
        return "NA"
    d = df.sort_values("Percent", ascending=False).head(n)
    return ", ".join(f"{r[label_col]} ({r['Percent']:.1f}%)" for _, r in d.iterrows())


def find(df, label_col, name):
    r = row_of(df, label_col, name)
    return f"{r['Percent']:.1f}%" if r is not None else "NA"


# --- 06 delay
dly_n, dly_m, dly_q1, dly_q3 = (g(k6, x) for x in ["valid_delay_n", "delay_median", "delay_q1", "delay_q3"])
pf_m, pf_q1, pf_q3, pf_n = (g(k6, x) for x in ["pedsfm_delay_median", "pedsfm_delay_q1", "pedsfm_delay_q3",
                                                "pedsfm_delay_n"])
on_n, on_m, on_q1, on_q3 = (g(k6, x) for x in ["onset_n", "onset_median", "onset_q1", "onset_q3"])
rho, rho_p, rho_n = g(k6, "spearman_comp_rho"), g(k6, "spearman_comp_p"), g(k6, "spearman_comp_n")
aor, alo, ahi, ap, astat = (g(k6, x) for x in ["adj_comp_Adjusted_OR_per_30d", "adj_comp_CI_low", "adj_comp_CI_high",
                                                "adj_comp_p_value", "adj_comp_Status"])
adj_n, adj_ev = g(k6, "adj_comp_N"), g(k6, "adj_comp_Events")
byphys = table(F6, "delay_by_initial_physician")
em = row_of(byphys, "Group", "EM/Urgent Care")
bo = table(F6, "delay_vs_binary_outcomes")
comp = row_of(bo, "Outcome", "Any documented complication")
pers = row_of(bo, "Outcome", "Persistent/recurrent disease")
txf = row_of(bo, "Outcome", "Any intervention instance failed")
sens = table(F6, "sensitivity_excluding_initial_ENT")
sc = row_of(sens, "Outcome", "Any complication")

adj_null = ok(alo, ahi) and alo <= 1 <= ahi
adj_txt = (f"OR {f(aor)} per 30 days (95% CI {f(alo)}–{f(ahi)}; {p_(ap)})" if astat == "fitted" and ok(aor, alo, ahi)
           else f"adjusted model not fitted ({astat})")

# --- 07 species
sp_n, sp_named = g(k7, "species_patients_n"), g(k7, "species_named_n")
sp = table(F7, "ntm_species")
mac = row_of(sp, "Species", "M. avium complex (MAC)")
non_mac = sp[(sp.Species != "M. avium complex (MAC)") & (sp.Species != "NTM, species not reported")] \
    if not sp.empty else sp
sp_rows = "\n".join(f"| {r.Species} | {int(r.Patients)} ({r.Percent:.1f}%) | {int(r['By culture only'])} | "
                    f"{int(r['By PCR only'])} | {int(r['By both'])} |" for _, r in sp.iterrows()) if not sp.empty else ""
non_mac_txt = ", ".join(f"{r.Species} ({int(r.Patients)})" for _, r in non_mac.iterrows()) if len(non_mac) else "none"

# --- 08 imaging
F8 = "08_imaging"
k8 = keys(F8)
tus, tct = table(F8, "us_findings"), table(F8, "ct_findings")
fo = table(F8, "imaging_features_vs_outcomes")
pb_k, pb_n = g(k8, "pts_imaged_before_specialist_k"), g(k8, "pts_imaged_before_specialist_n")
cx_k, cx_n = g(k8, "cxr_nodule_k"), g(k8, "cxr_nodule_n")


def top_find(t, n=3):
    if t.empty:
        return "NA"
    return ", ".join(f"{r.Finding.lower()} ({r.Percent:.1f}%)" for _, r in t.head(n).iterrows())


sig = fo[fo["Fisher p"] < 0.05] if not fo.empty else fo
fo_txt = "; ".join(f"{r.Feature.split(' (')[0]} → {r.Outcome.lower()}: {r['With feature: % outcome']:.0f}% vs "
                   f"{r['Without: % outcome']:.0f}% ({p_(r['Fisher p'])})" for _, r in sig.iterrows()) or "none with p < 0.05"


# --- 09 findings vs outcomes
F9 = "09_imaging_findings_outcomes"
dur9, cmp9 = table(F9, "findings_vs_duration"), table(F9, "findings_vs_complications")


succ9 = table(F9, "treatment_success_by_group")
_cx = row_of(succ9, "Group", "complete excision")
cx_rate = (f"overall, complete excision succeeded in {int(_cx['Patients all successful'])}/{int(_cx['Patients'])} "
           f"patients ({_cx['Patient success %']:.1f}%)") if _cx is not None else ""


def sig9(df, outcome=None):
    if df.empty:
        return "NA"
    if outcome:
        s = df[(df.Outcome == outcome) & (df["BH q"] < .05)]
        txt = [f"{r.Modality} {r.Finding.lower()} ({r['With: %']:.0f}% vs {r['Without: %']:.0f}%; "
               f"OR {fnum(r.OR)}, q = {ptxt(r['BH q'])})" for _, r in s.iterrows()]
    else:
        s = df[df["BH q"] < .05]
        txt = [f"{r.Modality} {r.Finding.lower()} (median {fnum(r['With: median'])} vs "
               f"{fnum(r['Without: median'])} months; q = {ptxt(r['BH q'])})" for _, r in s.iterrows()]
    return "; ".join(txt) or "none"


# ----------------------------------------------------------------------------- write README
L = []
w = L.append
w(f"""<!-- AUTO-GENERATED by scripts/s101_build_readme.py on {date.today().isoformat()} from {find_data_file().name}.
     Do not edit by hand: edit the script and re-run run_all.py. -->
{"> **SYNTHETIC TEST DATA - these numbers are meaningless.**" if SYNTHETIC else ""}

# The Diagnostic Odyssey of Pediatric NTM Cervicofacial Lymphadenitis

**Diagnostic delays, testing limitations, and histopathologic findings in a multicenter cohort.**
Authors: Natasha Lee, Ty Skyles, Josh Wiedermann

This repository reproduces every number and figure in the abstract. **It contains no patient data**: only code, figures, and aggregate text results. This page is regenerated automatically each time the analysis runs (last run: {date.today().isoformat()}).

> **Just want the numbers?** Read the short report below. Full details (definitions, denominators, 95% CIs) are in `{LINK_ROOT}/<folder>/results.txt`, all combined in [`{LINK_ROOT}/ALL_RESULTS.txt`]({LINK_ROOT}/ALL_RESULTS.txt).

---

## Abstract

**Objective.** To describe the diagnostic pathway of children with nontuberculous mycobacterial (NTM) cervicofacial lymphadenitis: time to specialist care, imaging, tuberculosis screening test performance, and histopathology.

**Methods.** Multicenter retrospective cohort (REDCap). All patients were included except those with the inclusion criterion "None of the above". Microbiologically confirmed NTM = positive NTM culture criterion or positive NTM PCR. Proportions use exact (Clopper–Pearson) 95% CIs; p-values are unadjusted and exploratory.

**Results.** {N} children{f" from {inst} institutions" if ok(inst) else ""} in {g(k1, "n_countries")} countries ({g(k1, "year_min")}–{g(k1, "year_max")}); median age {fnum(g(k1, "age_median"))} years; {pct(female_k, sex_n)} female. Symptoms lasted a median of {fnum(g(k1, "priorsymp_median"))} months before the first visit. Children first seen in pediatrics/family medicine waited a median of {fnum(pf_m)} days to reach ENT/ID. Among confirmed NTM, PPD was positive in {pct(ppd_k, ppd_n, 0)} and QuantiFERON in {pct(qft_k, qft_n, 0)}; the two tests disagreed in {pct(pr_d, pr_n, 0)} of paired results. Pathology showed necrotizing granulomas in {pct(nec, pn, 0)} and AFB in {pct(afb, pn, 0)}. Longer delay showed a {strength(rho) if ok(rho) else "NA"} unadjusted correlation with complications (ρ = {f(rho)}) {"but no association after adjustment" if adj_null else "that persisted after adjustment"} ({adj_txt.split(" (")[0]}).

**Conclusion.** Children with NTM lymphadenitis often see non-specialists first, tuberculosis screening tests perform poorly, and necrotizing granulomas are a more consistent pathologic marker than AFB staining.

---

## Results

### 1. Cohort and presentation
*Folder: `{F1}` (text only)*

| Measure | Result |
|---|---|
| Eligible patients | **{N}** ({g(k1, "n_records")} records; {g(k1, "n_excluded_none")} excluded) |
| Institutions / countries | {inst if ok(inst) else "report manually"} / {g(k1, "n_countries")} |
| Years of first presentation | {g(k1, "year_min")}–{g(k1, "year_max")} |
| Age, median (IQR) | {miqr(g(k1, "age_median"), g(k1, "age_q1"), g(k1, "age_q3"), " years")}; n = {g(k1, "age_n")} |
| Female | {kn(female_k, sex_n)} |
| Symptoms before first visit, median (IQR) | {miqr(g(k1, "priorsymp_median"), g(k1, "priorsymp_q1"), g(k1, "priorsymp_q3"), " months")}; n = {g(k1, "priorsymp_n")} |
| First physician seen | {phys_txt} |

**Imaging:** {g(k1, "imaging_rows")} studies in {g(k1, "imaging_patients")} patients — details in Section 2.

### 2. Imaging
*Folder: `{F8}`* — Details, denominators and all comparisons are in `{LINK_ROOT}/{F8}/results.txt`.

**Findings.** Among studies with findings recorded ({g(k8, "us_recorded")} ultrasounds, {g(k8, "ct_recorded")} CTs), the most common ultrasound findings were {top_find(tus)}; on CT, {top_find(tct)}. An unchecked finding means "not reported", not a confirmed absence.

{fig(F8, "fig1_findings_by_modality.png", "Imaging findings by modality", "Findings as % of studies with ≥1 finding recorded (exact 95% CI).")}
**Use.** {fig(F8, "fig2_imaging_per_patient.png", "Imaging per patient", "Studies per patient and the share of patients imaged with each modality.")}
Chest radiographs showed pulmonary nodules in {kn(cx_k, cx_n)}.

**Timing.** **{kn(pb_k, pb_n)}** patients with valid dates were imaged before their first ENT/ID visit.

{fig(F8, "fig5_imaging_timing.png", "Imaging timing", "Left: days from first physician visit to first imaging. Right: studies done before vs at/after the first ENT/ID visit.")}
**Imaging features and outcomes (unadjusted, exploratory).** Associations with p < 0.05: {fo_txt}. Only patients with findings recorded are compared; with 15 tests, some may be chance findings.

{fig(F8, "fig7_features_vs_outcomes.png", "Imaging features vs outcomes", "% with each outcome at last follow-up, feature present vs not reported; Fisher exact p.")}
#### Every US and CT finding vs disease duration and complications
*Folder: `{F9}`* — Each of the 7 ultrasound and 7 CT findings was compared between patients with the finding and evaluable patients without it (findings recorded on ≥1 study of that modality). Outcomes require follow-up: disease duration (`time_res`, months from presentation to last known disease; Mann–Whitney), any complication and fistula complication (Fisher exact; unadjusted odds ratio). q = Benjamini–Hochberg false-discovery-rate correction across the 14 findings for each outcome.

- **Longer disease duration (q < 0.05):** {sig9(dur9)}.
- **More/fewer complications (q < 0.05):** {sig9(cmp9, "Any complication")}.
- **Fistula (q < 0.05):** {sig9(cmp9, "Fistula complication")}.

All comparisons are unadjusted and exploratory. Disease duration also depends on how long each patient was followed.

{fig(F9, "fig1_findings_vs_duration.png", "Findings vs disease duration", "Median (IQR) months of disease with vs without each finding.")}
{fig(F9, "fig2_findings_vs_complications.png", "Findings vs complications", "% with any complication with vs without each finding; unadjusted OR and Fisher p.")}
{fig(F9, "fig3_findings_vs_fistula.png", "Findings vs fistula", "% with a fistula complication with vs without each finding.")}
**Imaging findings and complete-excision success.** Among patients who had a complete excision (`int_type` 4), success = every excision with a recorded `txfail` was not a treatment failure. {sig9(cmp9, "Success: complete excision") if sig9(cmp9, "Success: complete excision") != "none" else "No finding was associated with excision success after false-discovery-rate correction (all q ≥ 0.05)"}{"; " + cx_rate if cx_rate else ""}.

{fig(F9, "fig5_findings_vs_success_complete_excision.png", "Findings vs complete excision success", "% of patients whose complete excision succeeded, with vs without each finding; unadjusted OR and Fisher p.")}
**Lesion size.** Largest dimension on the first ultrasound: median {fnum(g(k8, "size_median"))} cm (n = {g(k8, "size_n")}).

{fig(F8, "fig8_lesion_size.png", "Lesion size", "Size distribution, size vs symptom duration, and median size by group (Mann–Whitney p).")}

### 3. Which NTM species?
*Folder: `{F7}`* — {sp_n} patients had an NTM identified by culture and/or PCR ({sp_named} with a species named). **M. avium complex** accounted for **{kn(int(mac.Patients), sp_n) if mac is not None else "NA"}** (95% CI {ci(int(mac.Patients), sp_n) if mac is not None else "NA"}). Other species: {non_mac_txt}.

| Species | Patients (% of {sp_n}) | Culture only | PCR only | Both |
|---|---|---|---|---|
{sp_rows}

{fig(F7, "fig1_ntm_species.png", "NTM species", "Species identified by culture and/or PCR (each patient counted once per species; exact 95% CI). Grey = NTM reported without a species.")}
Species come from the free-text culture and PCR result fields. AFB stain results alone are not counted as a species identification.

### 4. TB screening tests detect NTM poorly
*Folders: `{F2}`, `{F3}`* — {n_conf} children had microbiologically confirmed NTM. "Not obtained" and blank results were excluded, not counted as negative.

| Test (confirmed NTM) | Positive | 95% CI |
|---|---|---|
| PPD | **{kn(ppd_k, ppd_n)}** | {ci(ppd_k, ppd_n)} |
| QuantiFERON-TB Gold | **{kn(qft_k, qft_n)}** | {ci(qft_k, qft_n)} |

{fig(F2, "fig1_ppd_sensitivity.png", "PPD sensitivity", "PPD positivity among confirmed NTM.")}
{fig(F3, "fig1_quantiferon_sensitivity.png", "QuantiFERON sensitivity", "QuantiFERON positivity among confirmed NTM.")}
**PPD and QuantiFERON often disagreed:** among {pr_n} patients with both tests, **{kn(pr_d, pr_n)}** (95% CI {ci(pr_d, pr_n)}) were discordant, {pr_pq} of them PPD+/QFT−; kappa {fnum(pr_kappa)}, McNemar {p_(pr_p)}.

{fig(F2, "fig3_ppd_vs_quantiferon.png", "PPD vs QuantiFERON")}""")

links = [x for x in [link(F2, "fig2_ppd_result_by_confirmation_source.png", "PPD"),
                     link(F3, "fig2_quantiferon_result_by_confirmation_source.png", "QuantiFERON")] if x]
if links:
    w("Results by confirmation source: " + " · ".join(links))

w(f"""
### 5. Pathology: granulomas common, AFB often absent
*Folder: `{F4}`* — **{kn(bx_k, n4)}** had a biopsy or excision; {pn} had an analyzable pathology read.

| Finding (n = {pn}) | Result | 95% CI |
|---|---|---|
| Necrotizing granulomas | **{kn(nec, pn)}** | {ci(nec, pn)} |
| AFB positive | **{kn(afb, pn)}** | {ci(afb, pn)} |
| AFB and/or necrotizing granulomas | **{kn(either, pn)}** | {ci(either, pn)} |
| AFB positive, lab-confirmed NTM | **{kn(lab_afb, lab_n)}** | {ci(lab_afb, lab_n)} |

AFB was reported in {pct(lab_afb, lab_n)} of lab-confirmed vs {pct(cl_afb, cl_n)} of clinically diagnosed cases ({p_(p_afb)}); necrotizing granulomas: {pct(lab_nec, lab_n)} vs {pct(cl_nec, cl_n)} ({p_(p_nec)}). An unchecked AFB box means "not reported positive", not a proven negative stain.

{fig(F4, "fig0_cohort_flow.png", "Cohort flow", f"From {N} patients to {pn} with a pathology read.")}
{fig(F4, "fig1_afb_and_necrotizing.png", "AFB and necrotizing granulomas", "Necrotizing granulomas vs AFB, overall and by subgroup.")}
{fig(F4, "fig2_afb_by_identification_source.png", "AFB by identification source")}
### 6. Where the disease is
*Folder: `{F5}`* — Most common pathology-positive sites: {top(tp, "Level", 4)}. {g(k5, "path_any_positive_level_n")} of {g(k5, "path_cohort_n")} had ≥1 positive level.

{fig(F5, "Fig14a_pathology_infected_levels.png", "Pathology-positive levels")}
At the first physical exam (n = {g(k5, "first_exam_node_n")}), the most common sites were {top(te, "Level")}. Nodes were most often {top(ta, "Finding", 2).lower()}; fistula was present in {find(ta, "Finding", "Fistula")}.

{fig(F5, "Fig14c_first_physical_exam_distribution.png", "First exam levels")}{fig(F5, "14d_first_exam_lymph_appear.png", "First exam appearance")}
### 7. Delay to specialist care
*Folder: `{F6}`* — Days from first physician visit to first ENT/ID visit; {dly_n} of {N} patients had a valid delay ({N - dly_n if ok(N, dly_n) else "NA"} with missing or contradictory dates were excluded, not imputed).

- Overall delay: median **{miqr(dly_m, dly_q1, dly_q3, " days")}** (patients first seen by ENT = 0).
- After a **pediatrics/family medicine** visit: median **{fnum(pf_m)} days** (IQR {fnum(pf_q1)}–{fnum(pf_q3)}; n = {pf_n}){f"; after EM/urgent care: {fnum(em['median'])} days" if em is not None else ""}.
- Symptom onset → specialist: median **{miqr(on_m, on_q1, on_q3, " months")}** (n = {on_n}).

{fig(F6, "Fig16a_delay_distribution.png", "Delay distribution")}{fig(F6, "Fig16c_delay_by_initial_physician.png", "Delay by initial physician")}{fig(F6, "Fig16l_onset_to_specialist_distribution.png", "Onset to specialist distribution", f"Months from symptom onset to first ENT/ID visit (median {fnum(on_m)}; n = {on_n}). Values above the 95th percentile are not drawn but are included in all statistics.")}{fig(F6, "Fig16m_onset_to_specialist_components.png", "Onset to specialist components", "Where the time goes: onset to first physician, first physician to ENT/ID, and the total.")}
**Delay and outcomes (exploratory).**
- Complications: Spearman **ρ = {f(rho, '.3f')}, {p_(rho_p)}** (n = {rho_n}){f"; median delay {fnum(comp['Median_delay_yes_days'])} vs {fnum(comp['Median_delay_no_days'])} days with vs without a complication" if comp is not None else ""}.
- Adjusted model (explained below): **{adj_txt}**.""")
if pers is not None:
    w(f"- Persistent disease: ρ = {f(pers['Spearman_rho'])}, {p_(pers['Spearman_p'])}.")
if sc is not None:
    w(f"- Excluding children first seen by ENT, complications: ρ = {f(sc['rho'])}, {p_(sc['p_value'])}.")
if txf is not None:
    w(f"- Intervention failure (any intervention instance with `txfail` = 1): ρ = {f(txf['Spearman_rho'])}, "
      f"{p_(txf['Spearman_p'])} (n = {int(txf['N'])}; {int(txf['N_yes'])} with failure, {int(txf['N_no'])} without); "
      f"median delay {fnum(txf['Median_delay_yes_days'])} vs {fnum(txf['Median_delay_no_days'])} days.")
w("")
w(fig(F6, "Fig16f_delay_vs_complications.png", "Delay vs complications"))
w(fig(F6, "Fig16g_delay_vs_intervention_failure.png", "Delay vs intervention failure",
      "Delay to specialist in children with vs without a failed intervention."))
adj_expl = ("An odds ratio of 1 means no change in the odds of a complication for each additional 30 days of delay. "
            "Once age and initial ENT were accounted for, delay itself was not associated with complications; the "
            "unadjusted correlation appears to reflect who the child saw first rather than the length of the delay."
            if adj_null else "The association between delay and complications persisted after adjustment.")
w(f"""
#### Adjusted analysis: does delay still matter after accounting for other factors?

The unadjusted correlation above could be confounded: children who see ENT first have a delay of 0 days by definition and are also managed by a specialist from the start. To separate the effect of delay itself, we fit a **logistic regression**:

- **Outcome:** any documented complication at last follow-up (any of `comp___1`–`5` checked; requires `followup = 1`).
- **Exposure:** delay from first physician to first ENT/ID visit, **per 30 days**.
- **Adjusted for:** (1) **age at presentation** (years) and (2) **whether the first physician was ENT** (yes/no).
- **Not adjusted for:** treatment type (surgery, antibiotics, observation). Treatment happens *after* the delay and may be how delay affects outcomes (a mediator), so adjusting for it would hide part of the effect.
- **Sample:** {adj_n} patients with a valid delay, known age, and follow-up; {adj_ev} had a complication. The model is fitted only if n ≥ 30 with ≥ 10 events and ≥ 10 non-events.

**Result:** {adj_txt}. {adj_expl}
""")
w(fig(F6, "Fig16j_adjusted_complications.png", "Adjusted model",
      "Adjusted odds ratio (95% CI) for any complication per 30-day delay; dashed line at 1 = no association."))
others = [x for x in [link(F6, "Fig16e_delay_vs_persistent_disease.png", "16e persistent disease"),
                      link(F6, "Fig16h_delay_vs_fistula.png", "16h fistula"),
                      link(F6, "Fig16i_sensitivity_excluding_initial_ENT.png", "16i sensitivity"),
                      link(F6, "Fig16n_onset_to_specialist_by_initial_physician.png", "16n onset by physician")] if x]
if others:
    w("Other figures: " + " · ".join(others))

w(f"""
---

## Key definitions

- **Eligible:** everyone except `inclusion_criteria___10 = 1` ("None of the above").
- **Confirmed NTM:** positive-culture criterion (`inclusion_criteria___1`) or positive NTM result in `biop_pcr_results`.
- **NTM species:** named in `biop_culture_results` or `biop_pcr_results` text (MAC includes avium, intracellulare, hominissuis, marseillense); entries starting "No"/"Negative" are never assigned a species.
- **PPD / QuantiFERON:** "not obtained" (code 9) and blank are excluded, never counted negative.
- **Imaging:** one study = one imaging instance; findings use studies with ≥1 finding box checked; studies dated before the first physician visit are excluded from timing.
- **Pathology read:** biopsy/excision (`int_type` 3/4) with a node location and ≥1 pathology finding checked.
- **Outcomes:** recorded at last follow-up; require `followup = 1`.
- Figure axes are capped at the 95th percentile for readability; all statistics use all data.

---

## Running the code (collaborators with data access)

Python 3.10+.

```
py -m pip install -r requirements.txt      # Mac: python3 -m pip ...
py run_all.py                              # REDCap RAW export in data/ first; rebuilds results/ and this README
py run_all.py --synthetic                  # fake-data test (results_synthetic/, meaningless numbers)
py scripts\\s02_ppd.py                      # one analysis
py scripts\\s101_build_readme.py            # rebuild this README only
```

## Folder layout

```
run_all.py            runs every analysis, combines results, rebuilds README.md
data/                 REDCap export (private, never uploaded)
scripts/              common.py, tb_tests.py, s01–s09 analyses, s99 abstract check, s100 combine, s101 README
tests/                synthetic data generator
results/              .txt, .json, .png uploaded; tables/ and patient_level/ CSVs stay local
```

## Privacy

Only code, aggregate counts, and figures are uploaded. Record IDs, dates, and free text never appear; `.gitignore` blocks all CSV/Excel files. Some results include small cell counts—confirm public posting is consistent with the study's IRB approval and data-sharing terms.
""")

text = re.sub(r"\n{3,}", "\n\n", "\n".join(L)).strip() + "\n"
OUT.write_text(text, encoding="utf-8")
print(f"README written: {OUT}")
if missing:
    print("WARNING - not found (section shows NA or was skipped); run the full analysis first:")
    for m_ in dict.fromkeys(missing):
        print("   -", m_)
