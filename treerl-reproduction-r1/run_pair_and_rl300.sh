set -euo pipefail
umask 077
bash run_pair.sh
exec .eval-venv/bin/python -u run_300.py
