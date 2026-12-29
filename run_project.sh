#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

mode="${1:-run}"
python_cmd=""
for candidate in python3.12 python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] in ((3, 11), (3, 12)) else 1)' >/dev/null 2>&1; then
    python_cmd="$candidate"
    break
  fi
done
if [[ -z "$python_cmd" ]]; then
  echo "Install Python 3.11/3.12 or uv, then rerun." >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  if command -v uv >/dev/null 2>&1; then uv venv --python "$python_cmd" .venv; else "$python_cmd" -m venv .venv; fi
fi
python_cmd="$(pwd)/.venv/bin/python"
if ! "$python_cmd" -c 'import tensorflow, keras, ai_edge_litert, streamlit, pandas, numpy, sklearn, matplotlib, PIL, ipykernel, pyarrow' >/dev/null 2>&1; then
  "$python_cmd" -m pip install --upgrade pip
  "$python_cmd" -m pip install -r requirements.txt
fi
case "$mode" in
  --check)
    "$python_cmd" -m unittest discover -s tests -v
    test -f models/best_model_dynamic.tflite
    test -f models/class_names.json
    echo "Launcher verification passed. Run ./run_project.sh to start Leaf Lens."
    exit 0
    ;;
  --smoke-test)
    export PLANT_QUICK_MODE=1 PLANT_MODEL_DIR=outputs/quick_test/models PLANT_RESULTS_DIR=outputs/quick_test PLANT_RESUME=0
    ;;
  --fast)
    export PLANT_MODELS=MobileNetV2 PLANT_RESUME=1
    ;;
  --retrain)
    export PLANT_RESUME=0
    ;;
  run|"") ;;
  *) echo "Usage: $0 [--fast|--retrain|--smoke-test]" >&2; exit 2 ;;
esac
if [[ "$mode" == "--smoke-test" || "$mode" == "--fast" || "$mode" == "--retrain" || ! -f models/best_model.keras || ! -f models/best_model_dynamic.tflite || ! -f models/class_names.json ]]; then
  "$python_cmd" train.py
fi
exec "$python_cmd" -m streamlit run app.py
