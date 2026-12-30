r"""
Combines every results text file into ONE file:  results/ALL_RESULTS.txt
Order: 00_ABSTRACT_NUMBERS.txt, then each analysis folder's results.txt (01, 02, ...).
Only the shareable files are combined; nothing from results/patient_level/ (private) is included.

Run:  py scripts\s100_combine_results.py      (or via run_all.py, after the analyses)
"""
from datetime import date
from common import RESULTS_DIR

parts = []
abstract = RESULTS_DIR / "00_ABSTRACT_NUMBERS.txt"
if abstract.exists():
    parts.append(("Abstract numbers check", abstract))
for folder in sorted(p for p in RESULTS_DIR.iterdir() if p.is_dir() and p.name[:2].isdigit()):
    f = folder / "results.txt"
    if f.exists():
        parts.append((folder.name, f))
if not parts:
    raise SystemExit(f"No results found in {RESULTS_DIR}. Run run_all.py first.")

bar = "#" * 100
out = [bar, "NTM DIAGNOSTIC ODYSSEY - ALL RESULTS IN ONE FILE", f"Combined on {date.today().isoformat()}",
       "Each section below is an exact copy of one results file. Figures are in results/<section>/figures/.", bar,
       "", "CONTENTS"]
out += [f"  {i}. {name}   (results/{p.relative_to(RESULTS_DIR).as_posix()})" for i, (name, p) in enumerate(parts, 1)]
for i, (name, p) in enumerate(parts, 1):
    out += ["", "", bar, f"# {i}. {name.upper()}", f"# source: results/{p.relative_to(RESULTS_DIR).as_posix()}", bar, "",
            p.read_text(encoding="utf-8").rstrip()]
dest = RESULTS_DIR / "ALL_RESULTS.txt"
dest.write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"Combined {len(parts)} files -> {dest}")
