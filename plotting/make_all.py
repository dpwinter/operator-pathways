"""Draw all figures from results/*.json into figures/.

    python plotting/make_all.py               # Dataset III figures from the printed (rounded) couplings
    python plotting/make_all.py --unrounded   # Dataset III figures from the unrounded couplings (as in the paper)
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in ("fig1_concept.py", "fig2_datasets.py", "fig3_dataset1.py", "fig4_dataset2.py", "fig5_dataset3.py",
               "figS1_refinement.py"):
    print(script, flush=True)
    extra = ["--unrounded"] if "--unrounded" in sys.argv and script in ("fig5_dataset3.py", "figS1_refinement.py") else []
    subprocess.run([sys.executable, str(HERE / script)] + extra, check=True, cwd=HERE)
