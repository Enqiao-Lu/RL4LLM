set -euo pipefail
umask 077
export HF_HOME=/data/EnqiaoLu/treerl-sft/hf
export HF_DATASETS_CACHE=/data/EnqiaoLu/treerl-sft/arrow-cache
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HOME=/data/EnqiaoLu/treerl-sft/wandb-home
export NETRC="$HOME/.netrc"
export WANDB_DISABLE_CODE=true WANDB_LOG_MODEL=false
export OMP_NUM_THREADS=4
export TORCH_EXTENSIONS_DIR=/workspace/fudan/EnqiaoLu/treerl-sft-qwen14b-r1/.torch_extensions
out=/data/EnqiaoLu/treerl-sft/runs/"$1"
mkdir -p /data/EnqiaoLu/treerl-sft/runs
mkdir "$out"
.venv/bin/python -u tokenize_t1.py
exec .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=4 train.py --output "$out"

