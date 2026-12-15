set -euo pipefail
umask 077
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
for model in base sft; do
    .eval-venv/bin/python evaluate.py --model "$model"
    CUDA_VISIBLE_DEVICES='' .eval-venv/bin/python score_eval.py "$model"
done
