"""
Shared code used by every analysis script:
  * where the data and the results live
  * how the REDCap export is loaded (two loaders that match the original scripts exactly)
  * the patient-inclusion rule used by every analysis in this repository
  * the "microbiologically confirmed NTM" rule (culture criterion and/or positive PCR text)
  * statistics helpers (exact CIs, median/IQR, 2x2 agreement, McNemar, kappa)
  * STANDARD COMPARISON TESTS used by every figure (Fisher + exact OR, Mann-Whitney, Spearman, Holm)
  * a Report helper that writes results.txt, figures/*.png, tables/*.csv and key_numbers.json
"""
from pathlib import Path
from datetime import date, datetime
from functools import lru_cache
import json
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcdefaults() # same figure style on every computer (ignores local matplotlibrc)
import matplotlib.pyplot as plt
from scipy.stats import beta, binomtest, fisher_exact, mannwhitneyu, spearmanr
from scipy.stats.contingency import odds_ratio as _conditional_or
from statsmodels.stats.multitest import multipletests



# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
# run_all.py --synthetic points these two at synthetic test data / results_synthetic
RESULTS_DIR = Path(os.environ.get("NTM_RESULTS_DIR") or (ROOT / "results"))
PATIENT_DIR = RESULTS_DIR / "patient_level" # CSVs only -> blocked by .gitignore

# REDCap RAW-coded export name format, e.g. IncidenceGeographicD_DATA_2026-12-30_1537.csv
# (the LABELS export, IncidenceGeographicD_DATA_LABELS_..., does not match and is never used)
DATA_FILE_PATTERN = re.compile(
    r"^IncidenceGeographicD_DATA_(\d{4}-\d{2}-\d{2})_(\d{4})\.csv$", re.I)




pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 90)


COMP_COLS = ["comp___1", "comp___2", "comp___3", "comp___4", "comp___5"]
POS, NEG, NOT_OBTAINED = 1, 0, 9 # ppd / quant_gold codes (REDCap codebook)



def num(s):
    return pd.to_numeric(s, errors="coerce")



# ----------------------------------------------------------------------------- data
def _export_timestamp(p):
    """Date/time encoded in a REDCap export file name, or None if the name is not in the expected format."""
    m = DATA_FILE_PATTERN.match(p.name)
    if not m:
        return None
    try:
        return datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H%M")
    except ValueError:
        return None



@lru_cache(maxsize=None)
def _resolve_data_file(env_value):
    if env_value:
        p = Path(env_value).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"NTM_DATA_FILE points to a file that does not exist: {p}")
        print(f"DATA FILE (from NTM_DATA_FILE): {p.name}")
        return p

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Data folder not found: {DATA_DIR}")

    exports = [(ts, p) for p in DATA_DIR.iterdir() if p.is_file()
               for ts in [_export_timestamp(p)] if ts is not None]
    if not exports:
        csvs = sorted(q.name for q in DATA_DIR.glob("*.csv"))
        raise FileNotFoundError(
            "No REDCap RAW-coded export found in the 'data' folder.\n"
            "Expected a file named like IncidenceGeographicD_DATA_YYYY-MM-DD_HHMM.csv "
            "(not the LABELS export).\n"
            f"CSV files currently in {DATA_DIR}: {', '.join(csvs) if csvs else 'none'}")

    exports.sort(key=lambda t: t[0])
    newest_ts, newest = exports[-1]
    print(f"DATA FILE (most recent export, dated {newest_ts:%Y-%m-%d %H:%M}): {newest.name}")
    if len(exports) > 1:
        older = ", ".join(p.name for _, p in exports[:-1])
        print(f"NOTE: older exports also in data/ and ignored: {older}")
    return newest



def find_data_file():
    """Path to the data file: NTM_DATA_FILE if set, otherwise the most recent
    IncidenceGeographicD_DATA_YYYY-MM-DD_HHMM.csv in data/ (by the date/time in the file name)."""
    return _resolve_data_file(os.environ.get("NTM_DATA_FILE") or "")



def load_raw():
    """Loader used by original scripts 14 and 16 (pandas defaults: text such as 'NA' or 'N/A' = missing)."""
    d = pd.read_csv(find_data_file(), low_memory=False, dtype={"record_id": str})
    d["record_id"] = d["record_id"].astype(str).str.strip()
    return d



def load_raw_text():
    """Loader used by original scripts 02, 03 and 04: every cell read as text, only truly blank cells are
    missing, surrounding whitespace removed. Numbers are converted later with num()."""
    raw = pd.read_csv(find_data_file(), dtype=object, keep_default_na=False, na_values=[""])
    f = lambda x: x.strip() if isinstance(x, str) and x.strip() else (pd.NA if (isinstance(x, str) or pd.isna(x)) else x)
    raw = raw.map(f) if hasattr(raw, "map") else raw.applymap(f)
    return raw



def require(d, cols):
    missing = [c for c in cols if c not in d.columns]
    if missing:
        raise SystemExit("Missing columns (use the RAW-coded REDCap export, not the labels export): "
                         + ", ".join(missing))



# ----------------------------------------------------------------------------- inclusion rule
def eligible_patients(d):
    """The ONE inclusion rule used by every analysis here (original scripts 02, 03, 04, 14, 16):
    one non-repeating row per patient; exclude ANY patient with 'None of the above' checked
    (inclusion_criteria___10 = 1). Returns (eligible rows, records in export, number excluded)."""
    base = d[d["redcap_repeat_instrument"].isna()].copy()
    if base["record_id"].duplicated().any():
        raise SystemExit("Duplicate non-repeating rows for the same record_id. Nothing written.")
    none = num(base["inclusion_criteria___10"]).eq(1)
    return base.loc[~none].copy(), len(base), int(none.sum())



# ----------------------------------------------------------------------------- NTM confirmation
NEG_START = re.compile(r"^\s*(no\b|negative)", re.I)
NOT_REPORTED = re.compile(r"not reported", re.I)
NTM_WORDS = re.compile(r"mycobacter|\bmac\b|avium|intracellulare|haemophilum|hemaphilium|chelonae|"
                       r"abscessus|fortuitum|szulgai|atypical", re.I)



def classify_pcr(txt):
    """'positive', 'negative', 'unclassified', or NA (blank / 'Not reported') for one free-text PCR entry."""
    if pd.isna(txt) or not str(txt).strip():
        return pd.NA
    t = str(txt).strip()
    if NOT_REPORTED.search(t):
        return pd.NA
    if NEG_START.search(t):
        return "negative"
    if NTM_WORDS.search(t):
        return "positive"
    return "unclassified"



def ntm_confirmation(raw, base, instrument=None, neither_label="Neither"):
    """Microbiologically confirmed NTM = inclusion_criteria___1 = 1 (positive NTM culture)
    OR >= 1 positive NTM result in biop_pcr_results (any repeating instance; `instrument` limits the
    instances searched, exactly as in the original scripts). Returns (patient table, PCR audit table)."""
    rep = raw[raw["redcap_repeat_instrument"].notna()] if instrument is None \
        else raw[raw["redcap_repeat_instrument"].eq(instrument)]
    rep = rep.copy()
    rep["pcr_class"] = rep["biop_pcr_results"].map(classify_pcr).astype(object)
    is_pos = rep["pcr_class"].eq("positive").fillna(False).astype(bool)
    pos_ids = set(rep.loc[is_pos, "record_id"])
    out = pd.DataFrame({"record_id": base["record_id"].values,
                        "culture_criterion": num(base["inclusion_criteria___1"]).values})
    out["pcr_positive"] = out["record_id"].isin(pos_ids).astype(int)
    out["confirmed_ntm"] = ((out.culture_criterion == 1) | (out.pcr_positive == 1)).astype(int)
    out["source"] = np.select([(out.culture_criterion == 1) & (out.pcr_positive == 1),
                               out.culture_criterion == 1, out.pcr_positive == 1],
                              ["Culture + PCR", "Culture only", "PCR only"], default=neither_label)
    audit = rep.loc[rep["pcr_class"].notna().astype(bool), ["record_id", "biop_pcr_results", "pcr_class"]]
    return out, audit



# ----------------------------------------------------------------------------- statistics
def cp_ci(k, n):
    """Exact Clopper-Pearson 95% CI, in percent."""
    if not n:
        return np.nan, np.nan
    return (0.0 if k == 0 else beta.ppf(.025, k, n - k + 1) * 100,
            100.0 if k == n else beta.ppf(.975, k + 1, n - k) * 100)



def fmt(k, n):
    if not n:
        return "0/0 (not estimable)"
    lo, hi = cp_ci(k, n)
    return f"{k}/{n} ({k / n * 100:.1f}%; exact 95% CI {lo:.1f}-{hi:.1f})"



def ptxt(v):
    return "NA" if v is None or pd.isna(v) else ("<0.001" if v < 0.001 else f"{v:.3f}")



def pstr(v):
    """'p<0.001' or 'p=0.123' (for sentences)."""
    t = ptxt(v)
    return f"p{t}" if t.startswith("<") else f"p={t}"



def fnum(x, nd=2):
    """Number without trailing zeros: 31.0 -> '31', 56.50 -> '56.5', 0.25 -> '0.25'."""
    if x is None or pd.isna(x):
        return "NA"
    if np.isinf(float(x)):
        return "Inf"
    return f"{float(x):.{nd}f}".rstrip("0").rstrip(".")



def median_iqr(s):
    x = num(pd.Series(s)).dropna()
    if x.empty:
        return {"n": 0, "median": np.nan, "q1": np.nan, "q3": np.nan}
    return {"n": int(len(x)), "median": float(x.median()), "q1": float(x.quantile(.25)), "q3": float(x.quantile(.75))}



def miqr_txt(s, nd=2, unit=""):
    m = median_iqr(s)
    if not m["n"]:
        return "n=0"
    x = num(pd.Series(s)).dropna()
    return (f"median {fnum(m['median'], nd)}{unit} (IQR {fnum(m['q1'], nd)}-{fnum(m['q3'], nd)}); "
            f"range {fnum(x.min(), nd)}-{fnum(x.max(), nd)}; n={m['n']}")



def two_by_two(a, b, labels=(NEG, POS)):
    """rows = test a (negative, positive); cols = test b (negative, positive)."""
    return np.array([[int(((a == i) & (b == j)).sum()) for j in labels] for i in labels])



def agreement(t):
    """Agreement statistics for a 2x2 table t (rows = test A, cols = test B; order negative, positive)."""
    n = int(t.sum())
    out = dict(n_pairs=n)
    if n == 0:
        return out
    po = np.trace(t) / n
    pe = (t.sum(axis=0) * t.sum(axis=1)).sum() / n ** 2
    b, c = int(t[0, 1]), int(t[1, 0])
    out.update(percent_agreement=po, discordant_Aneg_Bpos=b, discordant_Apos_Bneg=c, discordant_total=b + c,
               mcnemar_exact_p=1.0 if b + c == 0 else binomtest(min(b, c), b + c, 0.5).pvalue)
    if pe < 1:
        kappa = (po - pe) / (1 - pe)
        se = np.sqrt(po * (1 - po) / (n * (1 - pe) ** 2))
        out.update(cohen_kappa=kappa, kappa_ci_low=kappa - 1.96 * se, kappa_ci_high=kappa + 1.96 * se)
    else:
        out["kappa_note"] = "not estimable (no variation in one or both tests)"
    return out



def heatmap_2x2(ax, t, row_labels, col_labels, title):
    ax.imshow(t, cmap="Blues", vmin=0, vmax=max(1, t.max()))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, t[i, j], ha="center", va="center", fontsize=16,
                    color="white" if t[i, j] > t.max() / 2 else "black")
    ax.set_xticks([0, 1], col_labels)
    ax.set_yticks([0, 1], row_labels)
    r = agreement(t)
    s = f"n={r['n_pairs']}"
    if "cohen_kappa" in r:
        s += f" | kappa {r['cohen_kappa']:.2f} ({r['kappa_ci_low']:.2f} to {r['kappa_ci_high']:.2f})"
    if "mcnemar_exact_p" in r:
        s += f" | McNemar p={r['mcnemar_exact_p']:.3g}"
    ax.set_title(f"{title}\n{s}", fontsize=10)



# ----------------------------------------------------------------------------- standard comparisons
# Every group comparison in the imaging scripts uses ONLY these functions, so the same test, effect size,
# testability rule, p-value format and multiple-testing correction appear in every table and figure.
#   binary exposure vs binary outcome  -> compare_binary(): % with vs without, Fisher exact p,
#                                        conditional maximum-likelihood OR with exact 95% CI (same conditional
#                                        model as Fisher; at the margin the CI can include 1 when p is just
#                                        under 0.05, because Fisher's two-sided p is not a central test)
#   binary group vs continuous value   -> compare_continuous(): median (IQR) per group, difference in
#                                        medians, two-sided Mann-Whitney U p
#   continuous vs continuous           -> compare_spearman(): Spearman rho and p
#   multiple testing                   -> add_holm(): Holm correction WITHIN one family (one outcome /
#                                        one analysis), never across scripts or across the whole project
# A comparison is "testable" only if both groups are non-empty (and, for binary outcomes, the outcome occurs
# and does not occur at least once). Untestable comparisons get p = NA and are not counted in the Holm family.
STATS_METHODS = ("Binary outcomes: Fisher exact test; OR = conditional MLE with exact 95% CI. "
                 "Continuous outcomes: Mann-Whitney U (medians). Correlation: Spearman. "
                 "Holm-adjusted p within each outcome family; unadjusted, exploratory.")


def compare_binary(exposed, outcome):
    e = pd.Series(exposed).astype(bool).to_numpy()
    o = pd.Series(outcome).astype(bool).to_numpy()
    a, b = int((e & o).sum()), int((e & ~o).sum())
    c, d = int((~e & o).sum()), int((~e & ~o).sum())
    r = {"Test": "Fisher exact", "n": a + b + c + d,
         "With: n": a + b, "With: events": a, "With: %": 100 * a / (a + b) if a + b else np.nan,
         "Without: n": c + d, "Without: events": c, "Without: %": 100 * c / (c + d) if c + d else np.nan,
         "OR": np.nan, "OR 95% CI low": np.nan, "OR 95% CI high": np.nan, "p": np.nan}
    if (a + b) and (c + d) and (a + c) and (b + d):
        tab = [[a, b], [c, d]]
        r["p"] = float(fisher_exact(tab)[1])
        res = _conditional_or(tab, kind="conditional")
        ci = res.confidence_interval(0.95)
        r.update({"OR": float(res.statistic), "OR 95% CI low": float(ci.low), "OR 95% CI high": float(ci.high)})
    return r


def compare_continuous(with_values, without_values):
    a, b = num(pd.Series(with_values)).dropna(), num(pd.Series(without_values)).dropna()
    ma, mb = median_iqr(a), median_iqr(b)
    r = {"Test": "Mann-Whitney U", "n": ma["n"] + mb["n"],
         "With: n": ma["n"], "With: median": ma["median"], "With: Q1": ma["q1"], "With: Q3": ma["q3"],
         "Without: n": mb["n"], "Without: median": mb["median"], "Without: Q1": mb["q1"], "Without: Q3": mb["q3"],
         "Difference in medians": ma["median"] - mb["median"] if ma["n"] and mb["n"] else np.nan, "p": np.nan}
    if ma["n"] and mb["n"]:
        r["p"] = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    return r


def compare_spearman(x, y):
    dd = pd.concat([num(pd.Series(x)), num(pd.Series(y))], axis=1).dropna()
    r = {"Test": "Spearman", "n": len(dd), "rho": np.nan, "p": np.nan}
    if len(dd) > 2 and dd.iloc[:, 0].nunique() > 1 and dd.iloc[:, 1].nunique() > 1:
        rho, p = spearmanr(dd.iloc[:, 0], dd.iloc[:, 1])
        r.update(rho=float(rho), p=float(p))
    return r


def add_holm(df, family_cols, pcol="p"):
    """Holm-adjusted p within each family (rows sharing the values of family_cols). Adds 'Holm p' and
    'Tests in family' (number of testable comparisons that the correction was applied to)."""
    df = df.copy()
    df["Holm p"] = np.nan
    df["Tests in family"] = 0
    fam = [family_cols] if isinstance(family_cols, str) else list(family_cols)
    for _, idx in df.groupby(fam, sort=False).groups.items():
        sub = df.loc[idx, pcol]
        ok = sub.notna()
        if ok.any():
            df.loc[sub[ok].index, "Holm p"] = multipletests(sub[ok].astype(float), method="holm")[1]
        df.loc[idx, "Tests in family"] = int(ok.sum())
    return df


def p_label(v, name="p"):
    """'p<0.001', 'p=0.012', 'p=NA' (same style in every table and figure)."""
    t = ptxt(v)
    return f"{name}{t}" if t.startswith("<") else f"{name}={t}"


def or_txt(r):
    if pd.isna(r.get("OR", np.nan)):
        return "OR NA"
    return f"OR {fnum(r['OR'])} ({fnum(r['OR 95% CI low'])}-{fnum(r['OR 95% CI high'])})"


def stat_annotation(r):
    """One label format for every comparison drawn on a figure."""
    if r.get("Test") == "Spearman":
        parts = [f"n={int(r['n'])}", f"rho {fnum(r['rho'])}"]
    else:
        parts = [f"n={int(r['With: n'])}/{int(r['Without: n'])}"]
        if r.get("Test") == "Fisher exact":
            parts.append(or_txt(r))
        else:
            parts.append(f"diff {fnum(r['Difference in medians'])}")
    parts += [p_label(r["p"]), p_label(r.get("Holm p", np.nan), "Holm p")]
    return "; ".join(parts)


def stats_footer(fig, extra=""):
    fig.text(0.01, -0.02, STATS_METHODS + (" " + extra if extra else ""), fontsize=7, ha="left", va="top",
             wrap=True, color="#404040")


def format_stats_table(df):
    """Readable copy of a comparison table for results.txt (raw numbers stay in the CSV)."""
    s = df.copy()
    if "With: events" in s:
        s["With"] = [f"{e}/{n} ({p:.1f}%)" if n else "0/0" for e, n, p in zip(s["With: events"], s["With: n"], s["With: %"])]
        s["Without"] = [f"{e}/{n} ({p:.1f}%)" if n else "0/0" for e, n, p in
                        zip(s["Without: events"], s["Without: n"], s["Without: %"])]
        s["OR (95% CI)"] = [or_txt(r).replace("OR ", "") for _, r in s.iterrows()]
    elif "With: median" in s:
        s["With"] = [f"n={int(n)}: {fnum(m)} ({fnum(a)}-{fnum(b)})" for n, m, a, b in
                     zip(s["With: n"], s["With: median"], s["With: Q1"], s["With: Q3"])]
        s["Without"] = [f"n={int(n)}: {fnum(m)} ({fnum(a)}-{fnum(b)})" for n, m, a, b in
                        zip(s["Without: n"], s["Without: median"], s["Without: Q1"], s["Without: Q3"])]
        s["Diff in medians"] = s["Difference in medians"].map(fnum)
    s["p"] = s["p"].map(ptxt)
    if "Holm p" in s:
        s["Holm p"] = s["Holm p"].map(ptxt)
    drop = [c for c in s.columns if c.startswith(("With:", "Without:")) or c in
            ("OR", "OR 95% CI low", "OR 95% CI high", "Difference in medians", "n")]
    s = s.drop(columns=drop)
    last = [c for c in ("p", "Holm p", "Tests in family") if c in s]
    return s[[c for c in s.columns if c not in last] + last]



# ----------------------------------------------------------------------------- reporting
class Report:
    """Collects printed output into results/<folder>/results.txt, saves figures to results/<folder>/figures/,
    headline numbers to key_numbers.json, aggregate tables to results/<folder>/tables/*.csv and patient-level
    tables to results/patient_level/*.csv. CSV files are never uploaded (see .gitignore)."""


    def __init__(self, folder, title, figures, script, definitions):
        self.folder = folder
        self.dir = RESULTS_DIR / folder
        self.fig_dir = self.dir / "figures"
        self.tab_dir = self.dir / "tables"
        for sub in (self.fig_dir, self.tab_dir): # clear stale outputs from earlier runs
            if sub.exists():
                for f in sub.iterdir():
                    if f.is_file():
                        f.unlink()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keys = {}
        bar = "=" * 100
        self.lines = [bar, title.upper(), f"Figures reproduced: {figures}", f"Produced by: scripts/{script}",
                      f"Data file: {find_data_file().name} Run date: {date.today().isoformat()}", bar, "",
                      "HOW TO READ THIS FILE",
                      " Every number shown in the figures in the 'figures' folder next to this file is printed below.",
                      " n/N = patients with the finding / patients evaluated. 95% CI = exact (Clopper-Pearson).",
                      " p-values are exploratory. 'Holm p' = Holm-adjusted within the family stated in each section.",
                      " No patient identifiers are written to this file.",
                      "", "DEFINITIONS USED", *[" " + l for l in definitions.strip().splitlines()],
                      "", bar, "RESULTS", bar]
        print("\n".join(self.lines[:6]))


    def __call__(self, *args):
        s = " ".join(str(a) for a in args)
        print(s)
        self.lines.append(s)


    def section(self, title):
        self("\n" + "-" * 100 + f"\n{title}\n" + "-" * 100)


    def table(self, df, **kw):
        self(df.to_string(index=False, **kw) if len(df) else "(no rows)")


    def save_fig(self, fig, name):
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(self.fig_dir / name, dpi=300, bbox_inches="tight")
        plt.close(fig)
        self(f"[figure saved: figures/{name}]")


    def key(self, name, value):
        if isinstance(value, (np.integer,)):
            value = int(value)
        elif isinstance(value, (np.floating,)):
            value = float(value)
        if isinstance(value, float) and not np.isfinite(value):
            value = None
        self.keys[name] = value


    def table_csv(self, df, name):
        """Aggregate table for Excel use (counts only, no identifiers). Blocked from GitHub with all CSVs."""
        self.tab_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.tab_dir / f"{name}.csv", index=False)


    def patient_csv(self, df, name):
        PATIENT_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(PATIENT_DIR / f"{self.folder}__{name}.csv", index=False)


    def finish(self):
        (self.dir / "results.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        (self.dir / "key_numbers.json").write_text(json.dumps(self.keys, indent=1, default=str), encoding="utf-8")
        print(f"\nSaved: {self.dir / 'results.txt'}")
