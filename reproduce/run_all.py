"""Run all reproduction scripts, compare with the paper and redraw all figures.

    python reproduce/run_all.py            # about 35 minutes
    python reproduce/run_all.py --full     # also the long pathway searches (about 20 minutes more)
The Dataset III analysis is run for the printed (rounded) and the unrounded couplings; the figures are drawn from
the unrounded ones, which reproduces the paper figures.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
full = "--full" in sys.argv
steps = [["train_dataset_III.py"], ["dataset_I.py"] + (["--bounds"] if full else []),
         ["dataset_II.py"] + (["--fine"] if full else []), ["dataset_III.py"], ["dataset_III.py", "--unrounded"],
         ["compare_to_paper.py"]]
for s in steps:
    print(f"\n=== reproduce/{' '.join(s)}", flush=True)
    subprocess.run([sys.executable, str(HERE / s[0])] + s[1:], check=True, cwd=HERE)
print("\n=== plotting/make_all.py", flush=True)
subprocess.run([sys.executable, str(ROOT / "plotting" / "make_all.py"), "--unrounded"], check=True,
               cwd=ROOT / "plotting")
