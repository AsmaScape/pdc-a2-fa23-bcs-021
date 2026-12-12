#!/usr/bin/env bash
# =============================================================================
# One-time bootstrap = Part-I.  Run it ON THE VM, inside the repo, once:
#   export KAGGLE_USERNAME=<kaggle user> KAGGLE_KEY=<kaggle key>
#   export DOCKERHUB_USER=<docker hub user> DOCKERHUB_TOKEN=<docker hub token>
#   bash scripts/bootstrap.sh
#
# 1. creates the two private Kaggle datasets (batches, checkpoint) if missing
# 2. runs the FIRST training on Kaggle (T4 x2, ~1 h) and waits for it
# 3. downloads model.pt + metrics.json into kaggle_out/
# 4. uploads them as the first checkpoint version
# 5. builds the image, pushes :latest and :build-0, starts the container
# Re-run with SKIP_TRAIN=1 to redo steps 4-5 from an existing kaggle_out/.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

ROLL="fa23-bcs-021"
KAGGLE_USER="${KAGGLE_USERNAME:?export KAGGLE_USERNAME first}"
: "${KAGGLE_KEY:?export KAGGLE_KEY first}"
: "${DOCKERHUB_USER:?export DOCKERHUB_USER first}" "${DOCKERHUB_TOKEN:?export DOCKERHUB_TOKEN first}"
[[ "${KAGGLE_KEY:-}" =~ ^[0-9a-f]{32}$ ]] || export KAGGLE_API_TOKEN="${KAGGLE_KEY:-}"  # legacy key = 32 hex chars, else a new-style API token

BATCH_DS="$KAGGLE_USER/pdc-a2-$ROLL-batches"
CKPT_DS="$KAGGLE_USER/pdc-a2-$ROLL-checkpoint"
KERNEL="$KAGGLE_USER/pdc-a2-$ROLL-train"
IMAGE="$DOCKERHUB_USER/$ROLL-food101"
APP_PORT="${APP_PORT:-8000}"
ACCELERATOR="${KAGGLE_ACCELERATOR:-NvidiaTeslaT4}"
VERSION="build-0"
OUT="kaggle_out"
TMPD="$(mktemp -d)"

wait_ready() {
  local ds="$1" st
  sleep 10
  for _ in $(seq 1 80); do
    st="$(kaggle datasets status "$ds" 2>&1 | tail -n 1)"
    echo "  $ds: $st"
    case "${st,,}" in *ready*) return 0 ;; esac
    sleep 15
  done
  echo "ERROR: $ds not ready"; return 1
}

make_dataset() {   # $1 = owner/slug ; creates it with a placeholder if it does not exist
  local ds="$1" dir="$TMPD/${1##*/}"
  if kaggle datasets status "$ds" 2>&1 | grep -qi ready; then echo "  $ds exists"; return; fi
  mkdir -p "$dir"
  echo "placeholder - replaced by the first real version" > "$dir/placeholder.txt"
  echo "{\"id\": \"$ds\", \"title\": \"${ds##*/}\", \"licenses\": [{\"name\": \"CC0-1.0\"}]}" \
    > "$dir/dataset-metadata.json"
  kaggle datasets create -p "$dir"          # private by default
  wait_ready "$ds"
}

echo "== 0. checking the Docker Hub token (fail fast, before an hour of training)"
echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin >/dev/null \
  || { echo "ERROR: Docker Hub login failed - check DOCKERHUB_USER / DOCKERHUB_TOKEN"; exit 1; }
docker logout >/dev/null 2>&1 || true

if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  echo "== 1. private Kaggle datasets"
  make_dataset "$BATCH_DS"
  make_dataset "$CKPT_DS"

  echo "== 2. first training run on Kaggle ($KERNEL)"
  mkdir -p "$TMPD/kernel"
  cp kaggle/train.py "$TMPD/kernel/"
  sed "s#YOUR_KAGGLE_USERNAME#$KAGGLE_USER#g" kaggle/kernel-metadata.json > "$TMPD/kernel/kernel-metadata.json"
  ACC=()
  if kaggle kernels push --help 2>&1 | grep -q -- '--accelerator'; then ACC=(--accelerator "$ACCELERATOR"); fi
  kaggle kernels push -p "$TMPD/kernel" "${ACC[@]}"
  sleep 60
  END=$(( $(date +%s) + 150 * 60 ))
  while :; do
    ST="$(kaggle kernels status "$KERNEL" 2>&1 | tail -n 1)"; ST="${ST##*has status}"
    echo "  $(date +%H:%M:%S) status:$ST"
    case "${ST,,}" in
      *complete*) break ;;
      *error*|*cancel*) kaggle kernels output "$KERNEL" -p "$OUT" -o -q || true
                        python3 jenkins/show_log.py "$OUT" 80; exit 1 ;;
    esac
    [ "$(date +%s)" -lt "$END" ] || { echo "ERROR: still running after 150 min"; exit 1; }
    sleep 60
  done

  echo "== 3. downloading the output"
  rm -rf "$OUT"; mkdir -p "$OUT"
  kaggle kernels output "$KERNEL" -p "$OUT" -o -q
  python3 jenkins/show_log.py "$OUT" 30
fi
test -s "$OUT/model.pt" && test -s "$OUT/metrics.json"
python3 - "$OUT/metrics.json" "$VERSION" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1])); m["model_version"] = sys.argv[2]
json.dump(m, open(sys.argv[1], "w"), indent=2)
print({k: m[k] for k in ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")})
EOF

echo "== 4. first checkpoint version"
mkdir -p "$TMPD/ckpt"
cp "$OUT/model.pt" "$OUT/metrics.json" "$TMPD/ckpt/"
echo "{\"id\": \"$CKPT_DS\", \"title\": \"pdc-a2-$ROLL-checkpoint\", \"licenses\": [{\"name\": \"CC0-1.0\"}]}" \
  > "$TMPD/ckpt/dataset-metadata.json"
kaggle datasets version -q -p "$TMPD/ckpt" -m "$VERSION first full training"
wait_ready "$CKPT_DS"

echo "== 5. docker build / push / run"
rm -rf model && mkdir -p model
cp "$OUT/model.pt" "$OUT/metrics.json" model/
docker build -t "$IMAGE:latest" -t "$IMAGE:$VERSION" .
echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker push -q "$IMAGE:$VERSION"
docker push -q "$IMAGE:latest"
docker rm -f food101-app >/dev/null 2>&1 || true
docker run -d --name food101-app --restart always -p "$APP_PORT:8000" "$IMAGE:$VERSION"
for _ in $(seq 1 40); do curl -fsS -m 5 "http://localhost:$APP_PORT/accuracy" && break; sleep 3; done
echo
echo "Bootstrap finished: the app is on port $APP_PORT, image $IMAGE:{latest,$VERSION}"
rm -rf "$TMPD"
