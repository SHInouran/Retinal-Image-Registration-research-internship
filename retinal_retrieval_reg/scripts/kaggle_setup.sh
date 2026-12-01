#!/usr/bin/env bash
# Kaggle environment setup for the COph100 registration pipeline.
#
# Use from a notebook cell after cloning the kaggle-fixes branch to /tmp/cbirfix:
#     !bash /tmp/cbirfix/retinal_retrieval_reg/scripts/kaggle_setup.sh
#
# It recreates /kaggle/working/CBIRreg with
#   * the pipeline scripts (this branch is the single source of truth),
#   * the RetinaRegNet runner (retinareg_register.py + retinareg_lib.py + ...),
#   * the python packages the runner needs (torch is already in the Kaggle image).
# The COph100 images themselves are loaded from Hugging Face by build_library.py
# and cached in data/.coph100_cache, so no dataset copy is needed.
set -euo pipefail

ROOT=/kaggle/working/CBIRreg
SRC=/tmp/cbirfix/retinal_retrieval_reg
MODEL_DIR="$ROOT/models/RetinaregNet/Scripts/Python Scripts"

echo "== 1/4 directories"
mkdir -p "$ROOT/scripts" "$ROOT/data" "$MODEL_DIR"

echo "== 2/4 scripts from the branch"
cp -f "$SRC"/scripts/*.py "$ROOT/scripts/"
cp -f "$SRC/models/RetinaregNet/Scripts/Python Scripts"/*.py "$MODEL_DIR"/
touch "$ROOT/scripts/__init__.py"

echo "== 3/4 python packages"
python -m pip install -q --no-input --no-warn-script-location \
    diffusers transformers accelerate safetensors datasets

echo "== 4/4 import checks"
cd "$ROOT"
python -m py_compile scripts/*.py
python -m scripts.build_library --help > /dev/null
echo "SCRIPTS_OK"
