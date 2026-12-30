# The Diagnostic Odyssey of Pediatric NTM Cervicofacial Lymphadenitis — analysis code

**Authors:** Natasha Lee, Ty Skyles, Josh Wiedermann

This repository has the code that reproduces every number and figure in the abstract
*"The Diagnostic Odyssey of Pediatric Nontuberculous Mycobacterial Cervicofacial Lymphadenitis: Diagnostic Delays,
Testing Limitations, and Histopathologic Findings in a Multicenter Cohort."*

**No patient data is in this repository.** Only code, figures, and plain-text summary results are uploaded.

---

## Just want the numbers? (no GitHub or Python knowledge needed)

1. Open the **`results`** folder above.
2. Click **`00_ABSTRACT_NUMBERS.txt`** — every number in the abstract, next to the value recomputed from the data.
3. For the details behind a number (definition, denominator, 95% CI, figure), open the folder named in the
   *Source folder* column, then click **`results.txt`**. Figures are in that folder's **`figures`** subfolder.

| Results folder | What it answers | Figures |
|---|---|---|
| `01_cohort_presentation_imaging` | Cohort size, age, sex, countries, sites, years; symptom duration before first visit; imaging use | none (text only) |
| `02_ppd` | PPD sensitivity in microbiologically confirmed NTM; PPD vs QuantiFERON discordance | `fig1_ppd_sensitivity`, `fig2_ppd_result_by_confirmation_source`, `fig3_ppd_vs_quantiferon` |
| `03_quantiferon` | QuantiFERON-TB Gold sensitivity in confirmed NTM | `fig1_quantiferon_sensitivity`, `fig2_quantiferon_result_by_confirmation_source` |
| `04_afb_pathology` | Biopsy/excision rate; AFB stain and necrotizing granulomas on pathology | `fig0_cohort_flow`, `fig1_afb_and_necrotizing`, `fig2_afb_by_identification_source` |
| `05_lymph_node_distribution` | Which node levels were pathology-positive; node levels and appearance at the first exam | `Fig14a_pathology_infected_levels`, `Fig14c_first_physical_exam_distribution`, `14d_first_exam_lymph_appear` |
| `06_delay_to_specialist` | Delay from first physician to ENT/ID; delay vs outcomes; symptom onset to specialist | `Fig16a`, `Fig16c`, `Fig16e`–`Fig16j`, `Fig16l`, `Fig16m`, `Fig16n` |

Figure file names match the original analysis scripts (02, 03, 04, 14, 16), so they can be matched to the
original slides. `fig3_ppd_vs_quantiferon` and `Fig16j_adjusted_complications` were added because the abstract
reports their numbers (paired-test discordance; adjusted odds ratio).

### Where each abstract number comes from

| Abstract statement | Results folder |
|---|---|
| 442 children, 6 institutions, 3 countries, 1999–2025, median age, % female | `01_cohort_presentation_imaging` |
| Symptom duration before first medical presentation (0.25 months) | `01_cohort_presentation_imaging` |
| Pediatrics/FM encounter to first ENT/ID evaluation (31 days) | `06_delay_to_specialist` |
| 989 imaging studies by modality | `01_cohort_presentation_imaging` |
| PPD sensitivity 23/46; PPD vs QuantiFERON discordance 22/35 | `02_ppd` |
| QuantiFERON sensitivity 1/14 | `03_quantiferon` |
| Biopsy or excision 418/442; AFB 106/279 and 38/76; necrotizing granulomas 250/279; either 255/279 | `04_afb_pathology` |
| Delay vs complications (Spearman ρ = 0.206) and adjusted OR per 30 days | `06_delay_to_specialist` |

---

## Key definitions (full versions are at the top of every `results.txt`)

* **Eligible patients:** everyone in the REDCap export except patients whose inclusion criterion
  "None of the above" is checked (`inclusion_criteria___10 = 1`). The same rule is used in every analysis.
* **Microbiologically confirmed NTM:** positive-NTM-culture inclusion criterion checked
  (`inclusion_criteria___1`) **or** a positive NTM result in the free-text PCR field (`biop_pcr_results`).
* **PPD / QuantiFERON:** "not obtained" (code 9) and blank are **excluded**, never counted as negative.
* **Pathology read:** a biopsy/excision instance (`int_type` 3 or 4) with a node location and ≥1 pathology finding
  checked. AFB+ = any `biop_pathread_*___4`; necrotizing granulomas = any `biop_pathread_*___1`. An unchecked AFB box
  means "not reported positive", not a proven negative stain.
* **Delay to specialist:** days from first physician visit (`physpresent_dt`) to the earlier of the first ID visit
  (`idpresent_dt`) or first ENT exam (`pe_phys = 1`). Patients first seen by ENT = 0 days. Missing or contradictory
  (negative) dates are excluded, never imputed.
* **Outcomes** (complications, persistent disease) are recorded at last follow-up and require `followup = 1`.
* All p-values are unadjusted and exploratory; 95% CIs for proportions are exact (Clopper-Pearson).

---

## Running the code (for collaborators with data access)

**One-time setup** (needs Python 3.10 or newer):

    Windows:  py -m pip install -r requirements.txt
    Mac:      python3 -m pip install -r requirements.txt

**Run everything:**

1. Put the REDCap **raw-coded** export in the `data` folder (see `data/README.md`).
2. Open a terminal in this folder (in VS Code: *Terminal → New Terminal*) and run:

       Windows:  py run_all.py
       Mac:      python3 run_all.py

3. Open `results/00_ABSTRACT_NUMBERS.txt`.

Other options:

    py run_all.py --data "C:\path\to\another_export.csv"    # use a different export
    py run_all.py --synthetic                              # test the code on FAKE data (no patient data needed)
    py scripts\s02_ppd.py                                  # run one analysis only

`--synthetic` writes a randomly generated fake export and puts its results in `results_synthetic/`
(never uploaded). Those numbers mean nothing; it only shows the code runs.

### Folder layout

```
NTM Diagnostic Analysis/
├── README.md                  <- this file
├── run_all.py                 <- runs every analysis, then the abstract check
├── requirements.txt           <- Python packages needed
├── .gitignore                 <- blocks all CSV / Excel / data files from GitHub
├── data/                      <- put the REDCap export here (private, never uploaded)
├── scripts/
│   ├── common.py              <- shared: file paths, data loading, inclusion rule, NTM confirmation, statistics, report writer
│   ├── tb_tests.py            <- shared PPD / QuantiFERON logic
│   ├── s01_cohort_presentation_imaging.py
│   ├── s02_ppd.py                         (original 02_ppd_diagnosis.py)
│   ├── s03_quantiferon.py                 (original 03_quant_gold.py)
│   ├── s04_afb_pathology.py               (original 04_afb_stain_all_ntm.py)
│   ├── s05_lymph_node_distribution.py     (original 14_lymph_node_analysis.py, figures 14a/14c/14d)
│   ├── s06_delay_to_specialist.py         (original 16_delay_to_specialist_care.py)
│   └── s99_check_against_abstract.py      <- writes results/00_ABSTRACT_NUMBERS.txt
├── tests/
│   └── make_synthetic_data.py <- fake data generator for testing
└── results/                   <- generated; .txt, .json and .png files are uploaded
    ├── 00_ABSTRACT_NUMBERS.txt
    ├── 01_cohort_presentation_imaging/results.txt ...
    ├── tables/ and patient_level/   <- CSVs, created locally, never uploaded
```

---

## Uploading to GitHub (first time)

Run these in a terminal **after** `run_all.py` has finished, so the results are included:

    cd "C:\Users\M338087.MFAD\OneDrive - Mayo Clinic\NTM Diagnostic Analysis"
    git init
    git add .
    git status
    git commit -m "Initial commit"
    git branch -M main
    git remote add origin https://github.com/<your-account>/<repo-name>.git
    git push -u origin main

Check the `git status` list before committing: **no `.csv`, `.xlsx`, or `data/` files should appear.**

To update after re-running the analysis:

    git add .
    git commit -m "Update results"
    git push

## Privacy

The repository contains only code, aggregate counts, and figures. Record IDs, dates, and free text never
appear in `results.txt` files; anything patient-level is written only to `results/patient_level/` (CSV, blocked
from upload). Some results include small cell counts; confirm public posting of aggregate results is consistent
with the study's IRB approval and data-sharing terms.
