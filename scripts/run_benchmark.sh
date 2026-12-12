#!/usr/bin/env bash
# Times ONE full epoch on 1 GPU and on 2 GPUs on Kaggle (for the Speedup section).
# Same train.py, only MODE = "benchmark". Takes ~12 min of GPU quota.
#   export KAGGLE_USERNAME=... KAGGLE_KEY=...
#   bash scripts/run_benchmark.sh          -> bench_out/bench.json
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE_USER="${KAGGLE_USERNAME:?export KAGGLE_USERNAME first}"
: "${KAGGLE_KEY:?export KAGGLE_KEY first}"
[[ "${KAGGLE_KEY:-}" =~ ^[0-9a-f]{32}$ ]] || export KAGGLE_API_TOKEN="${KAGGLE_KEY:-}"  # legacy key = 32 hex chars, else a new-style API token
KERNEL="$KAGGLE_USER/pdc-a2-fa23-bcs-021-bench"
D="$(mktemp -d)"

sed 's/^MODE = "auto"/MODE = "benchmark"/' kaggle/train.py > "$D/train.py"
grep -q '^MODE = "benchmark"' "$D/train.py"
sed "s#YOUR_KAGGLE_USERNAME#$KAGGLE_USER#g" bench/kernel-metadata.json > "$D/kernel-metadata.json"
ACC=()
if kaggle kernels push --help 2>&1 | grep -q -- '--accelerator'; then
  ACC=(--accelerator "${KAGGLE_ACCELERATOR:-NvidiaTeslaT4}")
fi
kaggle kernels push -p "$D" "${ACC[@]}"
sleep 60
while :; do
  ST="$(kaggle kernels status "$KERNEL" 2>&1 | tail -n 1)"; ST="${ST##*has status}"
  echo "$(date +%H:%M:%S) status:$ST"
  case "${ST,,}" in *complete*) break ;; *error*|*cancel*) break ;; esac
  sleep 60
done
rm -rf bench_out; mkdir -p bench_out
kaggle kernels output "$KERNEL" -p bench_out -o -q
python3 jenkins/show_log.py bench_out 40 || python jenkins/show_log.py bench_out 40
cat bench_out/bench.json
rm -rf "$D"
