set -euo pipefail
umask 077
export PYTHONUNBUFFERED=1 DEEPSPEED_TIMEOUT=720
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=4
export TORCH_EXTENSIONS_DIR=/workspace/fudan/EnqiaoLu/treerl-sft-qwen14b-r1/.torch_extensions
sftpy=/workspace/fudan/EnqiaoLu/treerl-sft-qwen14b-r1/.venv/bin/python
out=/data/EnqiaoLu/treerl-sft/runs/treerl-q14-sft-resume500-r1
"$sftpy" verify_resume_artifact.py 500
mkdir "$out"
(
export HF_HOME=/data/EnqiaoLu/treerl-sft/hf HF_DATASETS_CACHE=/data/EnqiaoLu/treerl-sft/arrow-cache
export HOME=/data/EnqiaoLu/treerl-sft/wandb-home
export NETRC="$HOME/.netrc" WANDB_DISABLE_CODE=true WANDB_LOG_MODEL=false
"$sftpy" -m torch.distributed.run --standalone --nproc-per-node=4 resume_sft_500.py --output "$out"
)
"$sftpy" verify_resume_artifact.py 626
.eval-venv/bin/python verify_pair.py
bash run_paired_then_rl300_v2.sh
