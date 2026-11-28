"""On Kaggle: copy the saved policies of earlier jobs, mounted as inputs, to results/era_diag where the scripts look for them.
The `_state.pt` files that let an evolution carry on (era_evolve.py --resume) come too."""
import glob
import os
import shutil

os.makedirs("results/era_diag", exist_ok=True)
found = sorted(glob.glob("/kaggle/input/**/*.pt", recursive=True))
for path in found:
    dst = os.path.join("results/era_diag", os.path.basename(path))
    tmp = f"{dst}.tmp.{os.getpid()}"
    shutil.copy(path, tmp)
    os.replace(tmp, dst)
print("copied", [os.path.basename(p) for p in found])
