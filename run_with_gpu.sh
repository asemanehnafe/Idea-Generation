set -euo pipefail

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export VLLM_USE_TRITON=${VLLM_USE_TRITON:-0}

echo "Using python: $(which python)"
python3 -c "import sys; print('Python exe:', sys.executable)"

python3 -m ipykernel install --user --name idea-venv --display-name "idea-venv" --force

python3 -m papermill train.ipynb output.ipynb -k idea-venv

