# Source from the repo root inside a pvc job.
# Uses the Intel GPU environment. Does not install or replace torch.

source .venv-xpu/bin/activate
PYLIB="$(dirname "$(dirname "$(readlink -f .venv-xpu/bin/python)")")/lib"
export LD_LIBRARY_PATH="$PWD/.venv-xpu/lib:$PYLIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HOME="${SCRATCH:-$HOME}/hf_cache"
export PIP_CACHE_DIR="${SCRATCH:-$HOME}/pip_cache"

python -c "import pandas" >/dev/null 2>&1 || pip install pandas
python -c "import exp1_routine_imitation" >/dev/null 2>&1 || pip install -e . --no-deps
