set -euo pipefail
umask 077
bash run_pair.sh
.eval-venv/bin/python compare_stages.py
.eval-venv/bin/python score_unseen.py
.eval-venv/bin/python -u run_300.py
.eval-venv/bin/python score_unseen.py final
echo 'TREE_RL_ALL_COMPARISONS_DONE 300'
