# pdc-a2-fa23-bcs-021 — Food-101 classifier with multi-GPU training and a Jenkins retraining loop

CSC334 Parallel and Distributed Computing, Assignment 2 · FA23-BCS-021

A ResNet-50 (ImageNet-pretrained) is fine-tuned on Food-101 on a Kaggle **GPU T4 x2**
notebook with PyTorch **DistributedDataParallel** (one process per GPU, NCCL all-reduce,
fp16 gradient compression, mixed precision). The model is served by a FastAPI app in a
Docker container on a cloud VM. A Jenkins Freestyle job retrains and redeploys the model
whenever a new data batch is pushed to `data/`.

```
git push data/batch_XX.csv ──► GitHub webhook ──► Jenkins (VM)
   │ 1 kaggle datasets version  (private batch dataset) + wait until ready
   │ 2 kaggle kernels push -p kaggle/   (train.py on T4 x2)
   │ 3 poll kaggle kernels status (40 min timeout)
   │ 4 kaggle kernels output -> model.pt, metrics.json
   └ 5 gate: new accuracy > curl $APP_URL/accuracy ?
        yes: checkpoint dataset version, docker build, push :latest + :build-N,
             docker rm -f / docker run  -> "model deployed"
        no : nothing changes            -> "model rejected"
```

## Results

| What | Result |
|---|---|
| First training (Part I) | ResNet-50, 16 epochs on all 70,700 `train.txt` images on 2× Tesla T4 (DDP): **53.4 min**. Top-1 accuracy on the 20,200 `test.txt` images: **0.8481** |
| One epoch, 1 GPU vs. 2 GPUs | 213.2 s vs. 167.8 s: speedup **1.27×**, parallel efficiency 64%. The 4 CPU cores of the Kaggle machine, which decode the JPEGs for both GPUs, are the most likely limit |
| Retrain (5 epochs, batch rows + 30,000 `train.txt` images) | about 10 min on Kaggle |
| Jenkins build #4 (`data/batch_00.csv`) | 0.8477, not above the serving 0.8481: **model rejected**, nothing changed |
| Jenkins build #5 (`data/batch_02.csv`) | 0.8494 (previous model 0.8481); the app was stopped on purpose, so it counted as 0: **model deployed** as `build-5` |

Live: app <http://13.238.44.78:8000/accuracy> · Jenkins job (readable without login)
<http://13.238.44.78:8080/job/pdc-a2-fa23-bcs-021/> · Docker Hub
<https://hub.docker.com/r/asmascape/fa23-bcs-021-food101>

## Repository layout

| Path | What |
|---|---|
| `config/FA23-BCS-021.json` | personal split config (seed 3357104) |
| `split.py` | the instructor's split script (unchanged) |
| `data/` | data batches pushed by the grader (`batch_XX.csv`: `image_id,label`) |
| `kaggle/train.py` | training script run on Kaggle: first run, retrain or benchmark |
| `kaggle/kernel-metadata.json` | Kaggle kernel definition (GPU, internet, 3 dataset sources) |
| `app/main.py` | FastAPI service: `GET /accuracy`, `POST /predict` |
| `Dockerfile` | CPU PyTorch image with the model and metrics baked in |
| `jenkins/build.sh` | the Jenkins "Execute shell" build step |
| `jenkins/show_log.py` | prints a short summary of the Kaggle log into the build console |
| `jenkins/configure_jenkins.sh`, `jenkins/jobs/` | Jenkins setup as code: plugins, security, the three jobs |
| `scripts/` | VM setup, one-time bootstrap, benchmark, test helpers |
| `bench/kernel-metadata.json` | kernel used for the 1-GPU vs 2-GPU epoch timing |
| `report/architecture.svg` | pipeline diagram |

## Split

```
python split.py config/FA23-BCS-021.json <food-101 folder with meta/ and images/> .
# train=70700 test=20200
```
`train.py` contains the same `split()` function and rebuilds the split on Kaggle from
`meta/`. The first run also writes `splits/train.txt` and `splits/test.txt` to its output.

## Training (`kaggle/train.py`)

* **First run** (no `model.pt` in the checkpoint dataset): ResNet-50 IMAGENET1K_V2,
  all 70,700 `train.txt` images, 16 epochs, SGD with Nesterov momentum (lr 0.02 for a
  batch of 2×64, 1 warm-up epoch, cosine decay), label smoothing 0.1, AMP, 2 GPUs.
  If the run would take longer than the time budget, the script lowers the epoch
  count after epoch 2, keeping at least 12 epochs. It writes `gpus` and `train_minutes`.
* **Retrain** (`model.pt` present): loads it, trains 5 epochs on the batch rows plus
  30,000 random `train.txt` images (lr 0.002, cosine). It keeps `gpus` and
  `train_minutes` from the first run, which are stored inside `model.pt`.
* Both runs evaluate top-1 accuracy on all 20,200 `test.txt` images and write
  `model.pt` and `metrics.json`.
* The script finds the Kaggle inputs by their content (Food-101 `meta/`, `model.pt`,
  and CSVs with an `image_id,label` header), so mount paths do not matter. It never
  trains on a `test.txt` image.

## App

```
GET  /accuracy -> {"accuracy": 0.83, "model_version": "build-3", "trained_on_batch": "batch_01",
                   "gpus": 2, "train_minutes": 52.1, "student_id": "FA23-BCS-021"}
POST /predict  (multipart, field "image") -> {"label": "apple_pie", "confidence": 0.93}
```
The values come from `metrics.json`, which is copied into the image with `model.pt`.
The preprocessing (resize 256, center-crop 224) is the same as in the Kaggle test.

## Jenkins job (Freestyle)

* SCM: Git, this repository, branch `*/main`.
* Build trigger: *GitHub hook trigger for GITScm polling*. GitHub webhook:
  `http://<jenkins-ip>:8080/github-webhook/`.
* Build environment: *Use secret text(s) or file(s)*:
  * Username and password (separated), credential `kaggle-api`, bound to
    `KAGGLE_USERNAME` / `KAGGLE_KEY`.
  * Username and password (separated), credential `dockerhub`, bound to
    `DOCKERHUB_USER` / `DOCKERHUB_TOKEN`.
* Build step, Execute shell: `bash jenkins/build.sh`.

## Running it yourself

```
bash scripts/setup_vm.sh                     # once, on an Ubuntu VM
export KAGGLE_USERNAME=... KAGGLE_KEY=... DOCKERHUB_USER=... DOCKERHUB_TOKEN=...
bash scripts/bootstrap.sh                    # first training + first deployment (build-0)
bash scripts/run_benchmark.sh                # 1-GPU vs 2-GPU epoch time
python scripts/check_predict.py http://<vm-ip>:8000 kaggle_out/samples
python scripts/make_test_batch.py kaggle_out/splits/train.txt data/batch_00.csv 1000
git add data/batch_00.csv && git commit -m "test batch" && git push   # triggers Jenkins
```
