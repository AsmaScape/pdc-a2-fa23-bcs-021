#!/usr/bin/env bash
# =============================================================================
# Jenkins "Execute shell" build step - PDC Assignment 2 (FA23-BCS-021)
#
#   new batch CSV pushed  ->  Kaggle dataset version  ->  retrain on Kaggle T4 x2
#   ->  download model.pt + metrics.json  ->  gate on accuracy
#   ->  better: checkpoint + docker build/push + redeploy  ("model deployed")
#       else  : nothing changes                           ("model rejected")
#
# Secrets come from Jenkins Credentials (Credentials Binding plugin):
#   KAGGLE_USERNAME / KAGGLE_KEY        (credential id: kaggle-api)
#   DOCKERHUB_USER  / DOCKERHUB_TOKEN   (credential id: dockerhub)
# Optional:  APP_PORT (8000)  APP_URL  KAGGLE_ACCELERATOR (NvidiaTeslaT4)
#            KERNEL_TIMEOUT_MIN (40)
# =============================================================================
set -euo pipefail

ROLL="fa23-bcs-021"
KAGGLE_USER="${KAGGLE_USERNAME:?KAGGLE_USERNAME not set (Jenkins credential binding)}"
: "${KAGGLE_KEY:?KAGGLE_KEY not set (Jenkins credential binding)}"
: "${DOCKERHUB_USER:?DOCKERHUB_USER not set}" "${DOCKERHUB_TOKEN:?DOCKERHUB_TOKEN not set}"
[[ "${KAGGLE_KEY:-}" =~ ^[0-9a-f]{32}$ ]] || export KAGGLE_API_TOKEN="${KAGGLE_KEY:-}"  # legacy key = 32 hex chars, else a new-style API token

BATCH_DS="$KAGGLE_USER/pdc-a2-$ROLL-batches"
CKPT_DS="$KAGGLE_USER/pdc-a2-$ROLL-checkpoint"
KERNEL="$KAGGLE_USER/pdc-a2-$ROLL-train"
IMAGE="$DOCKERHUB_USER/$ROLL-food101"
APP_PORT="${APP_PORT:-8000}"
APP_URL="${APP_URL:-http://localhost:$APP_PORT}"
CONTAINER="food101-app"
ACCELERATOR="${KAGGLE_ACCELERATOR:-NvidiaTeslaT4}"
TIMEOUT_MIN="${KERNEL_TIMEOUT_MIN:-40}"
BUILD_NUMBER="${BUILD_NUMBER:-0}"
VERSION="build-$BUILD_NUMBER"
CI="$PWD/.ci"

T0=$(date +%s)
mins_since() { awk -v a="$1" -v b="$(date +%s)" 'BEGIN { printf "%.1f", (b - a) / 60 }'; }
json_get() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }

wait_dataset_ready() {          # $1 = owner/slug, $2 = timeout seconds
  local ds="$1" end=$(( $(date +%s) + ${2:-900} )) st
  sleep 10
  while :; do
    st="$(kaggle datasets status "$ds" 2>&1 | tail -n 1 | tr -d '\r')"
    echo "    $(date +%H:%M:%S) dataset $ds: $st"
    case "${st,,}" in
      *ready*) return 0 ;;
      *error*|*fail*) echo "ERROR: dataset $ds failed to process"; return 1 ;;
    esac
    [ "$(date +%s)" -lt "$end" ] || { echo "ERROR: dataset $ds not ready in time"; return 1; }
    sleep 15
  done
}

echo "================ PDC A2 pipeline, $VERSION, commit $(git rev-parse --short HEAD) ================"
kaggle --version || true

# ---------------------------------------------------------------- (1) batch
echo "== [1/5] Batch file added or changed by the latest commit"
BATCH_FILE="$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ 2>/dev/null \
              | grep -iE '\.csv$' | tail -n 1 || true)"
if [ -z "$BATCH_FILE" ]; then
  echo "No new or changed batch CSV under data/ in the latest commit - nothing to do."
  exit 0
fi
BATCH_NAME="$(basename "$BATCH_FILE" .csv)"
echo "    batch: $BATCH_FILE ($(($(wc -l < "$BATCH_FILE") )) lines incl. header)"
head -n 3 "$BATCH_FILE"

# fail fast: a bad Docker Hub token must not surface only after a 20-minute retrain
hub_login() {   # docker prints a warning about stored credentials: show its output only on failure
  local out
  out="$(echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin 2>&1)" \
    || { echo "$out"; echo "ERROR: Docker Hub login failed - check the 'dockerhub' credential"; return 1; }
  echo "    Docker Hub login ok ($DOCKERHUB_USER)"
}
hub_login
docker logout >/dev/null 2>&1 || true

rm -rf "$CI"; mkdir -p "$CI/batch" "$CI/kernel" "$CI/out" "$CI/ckpt"
cp "$BATCH_FILE" "$CI/batch/"
cat > "$CI/batch/dataset-metadata.json" <<EOF
{"id": "$BATCH_DS", "title": "pdc-a2-$ROLL-batches", "licenses": [{"name": "CC0-1.0"}]}
EOF
echo "    uploading as a new version of $BATCH_DS"
kaggle datasets version -q -p "$CI/batch" -m "$BATCH_NAME (Jenkins $VERSION)"
wait_dataset_ready "$BATCH_DS" 900
for i in $(seq 1 40); do      # make sure the NEW version (with this file) is the live one
  if kaggle datasets files "$BATCH_DS" 2>/dev/null | grep -q "$BATCH_NAME.csv"; then
    echo "    $BATCH_NAME.csv is live in $BATCH_DS"; break
  fi
  [ "$i" -lt 40 ] || { echo "ERROR: $BATCH_NAME.csv not visible in $BATCH_DS"; exit 1; }
  sleep 15
done

# ---------------------------------------------------------------- (2) push
echo "== [2/5] Retraining on Kaggle: $KERNEL"
cp kaggle/train.py "$CI/kernel/train.py"
sed "s#YOUR_KAGGLE_USERNAME#$KAGGLE_USER#g" kaggle/kernel-metadata.json > "$CI/kernel/kernel-metadata.json"
ACC=()
if kaggle kernels push --help 2>&1 | grep -q -- '--accelerator'; then
  ACC=(--accelerator "$ACCELERATOR")
  echo "    accelerator: $ACCELERATOR (GPU T4 x2)"
fi
PUSH_T=$(date +%s)
echo "    $(date +%H:%M:%S) kaggle kernels push"
PUSH_OUT="$(kaggle kernels push -p "$CI/kernel" "${ACC[@]}" 2>&1)" || { echo "$PUSH_OUT"; exit 1; }
echo "$PUSH_OUT"
if echo "$PUSH_OUT" | grep -qi 'error'; then echo "ERROR: kernel push failed"; exit 1; fi

# ---------------------------------------------------------------- (3) poll
echo "== [3/5] Waiting for the Kaggle run (timeout $TIMEOUT_MIN min)"
END=$(( $(date +%s) + TIMEOUT_MIN * 60 ))
sleep 30
while :; do
  ST="$(kaggle kernels status "$KERNEL" 2>&1 | tail -n 1 | tr -d '\r')"
  ST="${ST##*has status}"
  echo "    $(date +%H:%M:%S) status:$ST"
  case "${ST,,}" in
    *complete*) echo "    Kaggle run complete, $(mins_since "$PUSH_T") min after the push"; break ;;
    *error*|*cancel*)
      echo "ERROR: the Kaggle run failed - last lines of its log:"
      kaggle kernels output "$KERNEL" -p "$CI/out" -o -q >/dev/null 2>&1 || true
      python3 jenkins/show_log.py "$CI/out" 60 || true
      exit 1 ;;
  esac
  if [ "$(date +%s)" -ge "$END" ]; then echo "ERROR: Kaggle run did not finish in $TIMEOUT_MIN min"; exit 1; fi
  sleep 30
done

# ---------------------------------------------------------------- (4) output
echo "== [4/5] Downloading model.pt and metrics.json"
kaggle kernels output "$KERNEL" -p "$CI/out" -o -q
ls -l "$CI/out" | grep -v '^total' || true
test -s "$CI/out/model.pt" && test -s "$CI/out/metrics.json" \
  || { echo "ERROR: model.pt / metrics.json missing in the kernel output"; ls -la "$CI/out"; exit 1; }
python3 jenkins/show_log.py "$CI/out" 25 || true
GOT_BATCH="$(json_get "$CI/out/metrics.json" trained_on_batch)"
[ "$GOT_BATCH" = "$BATCH_NAME" ] || echo "WARNING: kernel trained on '$GOT_BATCH', expected '$BATCH_NAME'"

# ---------------------------------------------------------------- (5) gate
echo "== [5/5] Gate: new model vs. the model that is serving now"
NEW_ACC="$(json_get "$CI/out/metrics.json" accuracy)"
CUR_JSON="$(curl -fsS -m 15 "$APP_URL/accuracy" 2>/dev/null || echo '{}')"
CUR_ACC="$(echo "$CUR_JSON" | python3 -c 'import json,sys
try: print(float(json.load(sys.stdin)["accuracy"]))
except Exception: print(0.0)')"
if [ "$CUR_JSON" = "{}" ]; then echo "    serving: nothing answers at $APP_URL/accuracy, so it counts as 0"
else echo "    serving: $CUR_JSON"; fi
echo "    new accuracy = $NEW_ACC, serving accuracy = $CUR_ACC"

if ! python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$NEW_ACC" "$CUR_ACC"; then
  echo "New model is not better ($NEW_ACC <= $CUR_ACC): keeping the current image and container."
  echo "model rejected (build took $(mins_since "$T0") min)"
  exit 0
fi

echo "    new model is better -> deploying $VERSION"
python3 - "$CI/out/metrics.json" "$VERSION" <<'EOF'
import json, sys
p, v = sys.argv[1], sys.argv[2]
m = json.load(open(p)); m["model_version"] = v
json.dump(m, open(p, "w"), indent=2)
EOF

# (a) new checkpoint version on Kaggle, so the next retrain starts from this model
cp "$CI/out/model.pt" "$CI/out/metrics.json" "$CI/ckpt/"
cat > "$CI/ckpt/dataset-metadata.json" <<EOF
{"id": "$CKPT_DS", "title": "pdc-a2-$ROLL-checkpoint", "licenses": [{"name": "CC0-1.0"}]}
EOF
kaggle datasets version -q -p "$CI/ckpt" -m "$VERSION accuracy $NEW_ACC ($BATCH_NAME)" \
  && wait_dataset_ready "$CKPT_DS" 600 || echo "WARNING: checkpoint upload not confirmed"

# (b) docker build + push :latest and :build-N
rm -rf model && mkdir -p model
cp "$CI/out/model.pt" "$CI/out/metrics.json" model/
docker build -t "$IMAGE:latest" -t "$IMAGE:$VERSION" .
hub_login
docker push -q "$IMAGE:$VERSION"
docker push -q "$IMAGE:latest"
echo "    pushed: $(docker inspect --format '{{index .RepoDigests 0}}' "$IMAGE:$VERSION")"
docker logout >/dev/null 2>&1 || true

# (c) replace the running container
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
docker run -d --name "$CONTAINER" --restart always -p "$APP_PORT:8000" "$IMAGE:$VERSION"
for i in $(seq 1 40); do
  if curl -fsS -m 5 "$APP_URL/accuracy" 2>/dev/null | grep -q "\"$VERSION\""; then break; fi
  sleep 3
done
echo "    now serving: $(curl -fsS -m 5 "$APP_URL/accuracy" || echo 'app not answering yet')"
docker image prune -f >/dev/null 2>&1 || true
echo "model deployed (build took $(mins_since "$T0") min)"
