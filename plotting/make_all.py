"""Draw all figures from results/*.json into figures/."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in ("fig1_concept.py", "fig2_datasets.py", "fig3_dataset1.py", "fig4_dataset2.py", "fig5_dataset3.py",
               "figS1_refinement.py"):
    print(script, flush=True)
    subprocess.run([sys.executable, str(HERE / script)], check=True, cwd=HERE)
