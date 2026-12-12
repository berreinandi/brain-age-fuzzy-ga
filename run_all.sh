#!/usr/bin/env bash
# Runs the full pipeline end to end.
# STATUS (midterm): placeholder. The Python steps still live in
# notebooks/01_brain_age_pipeline.ipynb and the fuzzy/GA steps in MATLAB.
# The final version will call the scripts in src/ in this order:
#   1. src/model/        download, preprocessing, DINOv2 features, ridge probes, signals
#   2. src/fuzzy/        hand-designed FIS
#   3. src/ga/           GA (3 seeds) and NSGA-II
#   4. src/agent/        LLM agent on validation/test cases
#   5. src/integration/  final evaluation on the test set, tables and figures
set -euo pipefail
SEED=42
echo "run_all.sh: not implemented yet (midterm stage). See README.md, 'How to reproduce'."
exit 1
