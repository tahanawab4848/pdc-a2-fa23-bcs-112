# Food-101 classifier - FA23-BCS-112

This repository contains the deterministic Food-101 split, Kaggle GPU training entrypoint, Flask/ONNX inference service, Docker packaging, and Jenkins retrain/deploy entrypoint for CSC334 Assignment 2.

Food-101 images remain in Kaggle. The repository stores only image IDs and configuration; the instructor's reserved 10% is never used by the first run.

## Verified baseline

The first Kaggle run used the attached Food-101 dataset on 2 x Tesla T4 GPUs for 15 epochs. The recorded top-1 test accuracy is `0.8262871287`, with `gpus=2`, `model_version=build-1`, and `trained_on_batch=none`. The run took 128.4 minutes, which is recorded honestly even though it is above the assignment's suggested 30-90 minute window.

The public serving image is [tahanawab1234/fa23-bcs-112-food101](https://hub.docker.com/r/tahanawab1234/fa23-bcs-112-food101), with `latest` and `build-1` tags. The service exposes:

```text
GET  /accuracy
POST /predict   (multipart field: image)
```

The container uses ONNX Runtime so the deployed image remains practical for a 4 GiB VM while retaining the PyTorch-trained ResNet-50 weights.

## Local run

The Dockerfile expects the generated `model.onnx` and `metrics.json` beside it (the Kaggle output or `tools/export_onnx.py` creates them). Then run:

```powershell
docker build -t fa23-bcs-112-food101 .
docker run --rm -p 8000:8000 fa23-bcs-112-food101
curl http://127.0.0.1:8000/accuracy
```

## Jenkins Freestyle configuration

Create a Freestyle job for this GitHub repository, enable **GitHub hook trigger for GITScm polling**, and set the build step to `bash jenkins-build.sh`. Configure credentials in Jenkins rather than in Git:

- `KAGGLE_CONFIG_DIR` or a secret file containing `kaggle.json`
- `DOCKERHUB_USERNAME` and secret text `DOCKERHUB_TOKEN`
- `KAGGLE_BATCH_DATASET`, `KAGGLE_CHECKPOINT_DATASET`, `KAGGLE_KERNEL_ID`, `DOCKERHUB_REPO`, and `APP_URL` as job environment variables

The script detects only `data/batch_*.csv` changed by the latest commit. It versions the private Kaggle batch dataset, pushes `kaggle/`, polls both operations with a 40-minute timeout, downloads the new checkpoint and metrics, and compares the new accuracy with `/accuracy`. A non-improving model prints `model rejected` and leaves the running container and image unchanged. An improving model is converted to ONNX when needed, pushed as `latest` and `build-$BUILD_NUMBER`, replaces the container, and prints `model deployed`.

The GitHub webhook URL is:

```text
http://<jenkins-ip>:8080/github-webhook/
```

## Repository layout

```text
config/<roll>.json  split.py  kaggle/  app/  Dockerfile
jenkins-build.sh    jenkins-build.ps1  docker-compose.yml
```
