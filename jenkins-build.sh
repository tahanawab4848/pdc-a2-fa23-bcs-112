#!/usr/bin/env bash
set -euo pipefail

# Jenkins Freestyle "Execute shell" entrypoint. Credentials are injected by
# Jenkins; no Kaggle or Docker Hub secret is stored in this repository.
export KAGGLE_CONFIG_DIR="${KAGGLE_CONFIG_DIR:-$WORKSPACE/.kaggle}"
mkdir -p "$KAGGLE_CONFIG_DIR"

batch="$(git diff --name-only HEAD~1 HEAD -- data/ | grep -E '^data/batch_[^/]+\.csv$' | head -n1 || true)"
if [[ -z "$batch" ]]; then
  echo "No new batch file; stopping successfully."
  exit 0
fi
echo "Batch detected: $batch"

: "${KAGGLE_BATCH_DATASET:?Set KAGGLE_BATCH_DATASET to the private batch dataset slug}"
: "${KAGGLE_CHECKPOINT_DATASET:?Set KAGGLE_CHECKPOINT_DATASET to the private checkpoint dataset slug}"
: "${KAGGLE_KERNEL_ID:?Set KAGGLE_KERNEL_ID to the Kaggle kernel slug}"
: "${DOCKERHUB_REPO:?Set DOCKERHUB_REPO to the public image repository}"
: "${APP_URL:?Set APP_URL to the running app URL, e.g. http://127.0.0.1:8000}"
: "${DOCKERHUB_USERNAME:?Set DOCKERHUB_USERNAME to the Docker Hub username}"
: "${DOCKERHUB_TOKEN:?Inject DOCKERHUB_TOKEN as a Jenkins secret text credential}"

batch_dir="$WORKSPACE/.jenkins-batch"
rm -rf "$batch_dir"
mkdir -p "$batch_dir"
cp "$batch" "$batch_dir/"
cat > "$batch_dir/dataset-metadata.json" <<EOF
{"title":"Food101 assignment batches","id":"$KAGGLE_BATCH_DATASET","licenses":[{"name":"CC0-1.0"}]}
EOF
# Kaggle accepts a version update from the directory containing the CSV. If a
# metadata file already exists in Jenkins, prefer it over the generated one.
if [[ -f data/dataset-metadata.json ]]; then cp data/dataset-metadata.json "$batch_dir/dataset-metadata.json"; fi
kaggle datasets version -p "$batch_dir" -m "batch from ${GIT_COMMIT:-$BUILD_NUMBER}" --dir-mode zip

deadline=$((SECONDS + 2400))
while (( SECONDS < deadline )); do
  status="$(kaggle datasets status "$KAGGLE_BATCH_DATASET" --raw 2>/dev/null || true)"
  echo "dataset status: $status"
  if grep -qiE 'ready|complete|success' <<<"$status"; then break; fi
  if grep -qiE 'error|failed' <<<"$status"; then echo "$status"; exit 1; fi
  sleep 30
done
(( SECONDS < deadline )) || { echo "Timed out waiting for Kaggle dataset"; exit 1; }

kaggle kernels push -p kaggle/
deadline=$((SECONDS + 2400))
while (( SECONDS < deadline )); do
  status="$(kaggle kernels status "$KAGGLE_KERNEL_ID" --raw 2>/dev/null || true)"
  echo "kernel status: $status"
  if grep -qiE 'complete|success' <<<"$status"; then break; fi
  if grep -qiE 'error|failed|cancelled' <<<"$status"; then echo "$status"; exit 1; fi
  sleep 60
done
(( SECONDS < deadline )) || { echo "Timed out waiting for Kaggle kernel"; exit 1; }

output="$WORKSPACE/.kaggle-output"
rm -rf "$output"
mkdir -p "$output"
kaggle kernels output "$KAGGLE_KERNEL_ID" -p "$output" --force
cp "$output/model.pt" "$WORKSPACE/model.pt"
cp "$output/metrics.json" "$WORKSPACE/metrics.json"
[[ -f "$output/model.onnx" ]] && cp "$output/model.onnx" "$WORKSPACE/model.onnx"
if [[ ! -f "$WORKSPACE/model.onnx" ]]; then
  python tools/export_onnx.py "$WORKSPACE/model.pt" "$WORKSPACE/model.onnx"
fi
python - "${BUILD_NUMBER:-manual}" <<'PY'
import json
import sys
path = "metrics.json"
data = json.load(open(path))
data["model_version"] = f"build-{sys.argv[1]}"
json.dump(data, open(path, "w"), indent=2)
PY

old_accuracy="$(curl -fsS "$APP_URL/accuracy" | python -c 'import json,sys; print(float(json.load(sys.stdin).get("accuracy",0)))' || echo 0)"
new_accuracy="$(python -c 'import json; print(float(json.load(open("metrics.json"))["accuracy"]))')"
echo "old_accuracy=$old_accuracy new_accuracy=$new_accuracy"

if python - "$old_accuracy" "$new_accuracy" <<'PY'
import sys
if float(sys.argv[2]) <= float(sys.argv[1]):
    print("model rejected")
    raise SystemExit(2)
PY
then
  :
else
  result=$?
  [[ "$result" -eq 2 ]] && exit 0
  exit "$result"
fi

checkpoint_dir="$WORKSPACE/.checkpoint-dataset"
rm -rf "$checkpoint_dir"
mkdir -p "$checkpoint_dir"
cp "$WORKSPACE/model.pt" "$WORKSPACE/metrics.json" "$WORKSPACE/model.onnx" "$checkpoint_dir/"
cat > "$checkpoint_dir/dataset-metadata.json" <<EOF
{"title":"Food101 FA23-BCS-112 checkpoint","id":"$KAGGLE_CHECKPOINT_DATASET","licenses":[{"name":"CC0-1.0"}]}
EOF
kaggle datasets version -p "$checkpoint_dir" -m "checkpoint ${BUILD_NUMBER:-manual}" --dir-mode zip
docker login -u "$DOCKERHUB_USERNAME" --password-stdin <<<"$DOCKERHUB_TOKEN"
docker build -t "$DOCKERHUB_REPO:latest" -t "$DOCKERHUB_REPO:build-${BUILD_NUMBER:-manual}" .
docker push "$DOCKERHUB_REPO:latest"
docker push "$DOCKERHUB_REPO:build-${BUILD_NUMBER:-manual}"
docker rm -f food101-api 2>/dev/null || true
docker run -d --name food101-api --restart always -p "${APP_PORT:-8000}:8000" "$DOCKERHUB_REPO:latest"
echo "model deployed"
