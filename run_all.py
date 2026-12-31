"""
Run every analysis in order, check the numbers against the abstract, list data-quality flags,
and combine all results into results/ALL_RESULTS.txt.

    Windows:  py run_all.py                  Mac:  python3 run_all.py
    Use a different export:      py run_all.py --data "C:\\path\\to\\export.csv"
    Test without patient data:   py run_all.py --synthetic   (fake data -> results_synthetic/, never uploaded)

Before running on real data, put the REDCap RAW export (CSV) in the 'data' folder.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ["s01_cohort_presentation_imaging.py", "s02_ppd.py", "s03_quantiferon.py", "s04_afb_pathology.py",
           "s05_lymph_node_distribution.py", "s06_delay_to_specialist.py", "s07_ntm_species.py", "s08_ntm_species_by_region.py","s09_ntm_species_by_age.py", "s10_ntm_species_by_sex.py", "s11_ntm_species_by_race.py",
           "s98_data_quality_check.py",          # PRIVATE output: results/patient_level/data_quality_flags.txt
           "s99_check_against_abstract.py",
           "s100_combine_results.py", "s101_build_readme.py"]            # results/ALL_RESULTS.txt (shareable; no record IDs)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", help="path to the REDCap raw export CSV (default: the export in data/)")
ap.add_argument("--synthetic", action="store_true", help="run on generated FAKE data to test the code")
args = ap.parse_args()

env = os.environ.copy()
if args.synthetic:
    fake = ROOT / "tests" / "synthetic_export.csv"
    subprocess.run([sys.executable, str(ROOT / "tests" / "make_synthetic_data.py"), str(fake)], check=True)
    env["NTM_DATA_FILE"] = str(fake)
    env["NTM_RESULTS_DIR"] = str(ROOT / "results_synthetic")
    print("*** SYNTHETIC (FAKE) DATA - numbers are meaningless; results go to results_synthetic/ ***", flush=True)
elif args.data:
    env["NTM_DATA_FILE"] = str(Path(args.data).expanduser().resolve())

failed = []
for s in SCRIPTS:
    print("\n" + "#" * 100 + f"\n# RUNNING {s}\n" + "#" * 100, flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / s)], cwd=ROOT / "scripts", env=env)
    print(f"# {s} finished in {time.time() - t0:.0f} s" + ("" if r.returncode == 0 else " ** FAILED **"), flush=True)
    if r.returncode:
        failed.append(s)

out = "results_synthetic" if args.synthetic else "results"
print("\n" + "=" * 100)
print(f"ALL DONE - results are in the '{out}' folder." if not failed else f"FAILED: {', '.join(failed)}")
print(f"Shareable: {out}/ALL_RESULTS.txt and {out}/00_ABSTRACT_NUMBERS.txt")
print(f"PRIVATE (record IDs, never uploaded): {out}/patient_level/data_quality_flags.txt")
sys.exit(1 if failed else 0)
