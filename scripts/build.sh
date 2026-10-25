#!/usr/bin/env bash
# Convert src/<name>.py to notebooks/<name>.ipynb and execute it in place, logging to data/logs/<name>.log.
# Usage: scripts/build.sh 07_lost_in_the_middle
set -euo pipefail
cd "$(dirname "$0")/.."
name="$1"
mkdir -p data/logs
.venv/bin/jupytext --to ipynb "src/$name.py" -o "notebooks/$name.ipynb"
cd notebooks
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=paper_labs "$name.ipynb" \
  > "../data/logs/$name.log" 2>&1
echo "exit $?" >> "../data/logs/$name.log"
