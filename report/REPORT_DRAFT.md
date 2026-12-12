# FA23-BCS-021 — Assignment 2: Multi-GPU training, containerized serving and automated retraining

Asma Noor · FA23-BCS-021 · CSC334 Parallel and Distributed Computing, BCS-7

GitHub: https://github.com/AsmaScape/pdc-a2-fa23-bcs-021 ·
Docker Hub: https://hub.docker.com/r/asmascape/fa23-bcs-021-food101 ·
App: http://13.238.44.78:8000/accuracy · Jenkins: http://13.238.44.78:8080/job/pdc-a2-fa23-bcs-021/

<!-- Fill every <...> and [[...]] and add the screenshots. Keep the report to 6 pages or fewer,
     with at least 8 screenshots. Export it as FA23-BCS-021.pdf. -->

## Architecture

![Architecture](architecture.svg)

The pipeline has four parts:

* **GitHub** holds the code and the data batches. A batch lists only image IDs; the images
  stay in the Food-101 dataset on Kaggle.
* **Jenkins** runs on an EC2 VM ([[instance type]], 4 GB RAM). A push to the repository
  fires a GitHub webhook, and Jenkins runs `jenkins/build.sh`.
* **Kaggle** does all GPU work. `train.py` runs as a private kernel on GPU T4 x2. It reads
  three datasets: Food-101, a private *batches* dataset (the new CSV) and a private
  *checkpoint* dataset (the last deployed `model.pt`).
* **Docker** serves the model. The FastAPI app runs in a container on the same VM, and
  its image is on Docker Hub with the tags `:latest` and `:build-N`.

Training uses data parallelism with PyTorch DistributedDataParallel:

* One process runs on each T4. Each process trains on a disjoint half of every epoch
  (DistributedSampler).
* After every backward pass, the gradients are averaged with an NCCL ring all-reduce.
  They are compressed to fp16 first, which halves the traffic.
* Mixed precision (AMP) and channels-last tensors use the T4 tensor cores.
* JPEG decoding and augmentation run in CPU DataLoader workers, which send uint8
  tensors to the GPU. Normalization is done on the GPU to save CPU time.

The model is a ResNet-50 pretrained on ImageNet (IMAGENET1K_V2). Its classifier layer
is replaced with a 101-class linear layer.

| | First run | Retrain |
|---|---|---|
| Data | all 70,700 train.txt images | batch rows + 30,000 random train.txt images |
| Epochs | 16 (cosine, 1 warm-up epoch) | 5 (cosine) |
| Learning rate | SGD-Nesterov 0.02 | SGD-Nesterov 0.002 |
| Test | top-1 on all 20,200 test.txt images | same |
| Result | accuracy [[0.xxxx]], [[xx.x]] min | accuracy [[0.xxxx]], [[xx.x]] min |

The 30,000 old images in each retrain keep the model from forgetting the classes that
are not in the new batch.

## Jenkins

The Freestyle project `pdc-a2-fa23-bcs-021` is set up as follows:

* **SCM:** Git, `https://github.com/AsmaScape/pdc-a2-fa23-bcs-021.git`, branch `*/main`.
* **Build trigger:** *GitHub hook trigger for GITScm polling*. The GitHub webhook is
  `http://13.238.44.78:8080/github-webhook/`.
* **Secrets:** Two Jenkins credentials are bound as environment variables, so neither
  key is ever in the repository or the log:
  * `kaggle-api` → `KAGGLE_USERNAME` and `KAGGLE_KEY`
  * `dockerhub` → `DOCKERHUB_USER` and `DOCKERHUB_TOKEN`
* **Build step:** Execute shell `bash jenkins/build.sh`.
* **Visibility:** *Logged-in users can do anything*, with *Allow anonymous read access* ticked.

[[Screenshot 1: Jenkins job → Source Code Management (Git URL, branch)]]

[[Screenshot 2: Build Triggers (GitHub hook trigger for GITScm polling) + Build Environment (credential bindings)]]

[[Screenshot 3: Build step "Execute shell"]]

[[Screenshot 4: GitHub → Settings → Webhooks, showing a green tick on the last delivery]]

[[Screenshot 5: Manage Jenkins → Security → Authorization with anonymous read]]

The shell script (`jenkins/build.sh`, shortened; the full script is in the repository):

```bash
BATCH_FILE=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -iE '\.csv$' | tail -n1)
[ -z "$BATCH_FILE" ] && { echo "No new batch - nothing to do"; exit 0; }
# (1) upload the batch as a new version of the private dataset, wait for "ready"
kaggle datasets version -p .ci/batch -m "$BATCH_NAME (build-$BUILD_NUMBER)"
wait_dataset_ready "$KAGGLE_USERNAME/pdc-a2-fa23-bcs-021-batches"
# (2) retrain on Kaggle T4 x2
kaggle kernels push -p .ci/kernel --accelerator NvidiaTeslaT4
# (3) poll every 30 s, fail on error / cancel / 40 min timeout
kaggle kernels status "$KERNEL"
# (4) fetch the result
kaggle kernels output "$KERNEL" -p .ci/out          # model.pt, metrics.json
# gate
NEW=$(json .ci/out/metrics.json accuracy); CUR=$(curl -s $APP_URL/accuracy || echo 0)
if NEW > CUR:
    kaggle datasets version -p .ci/ckpt            # new checkpoint (model.pt)
    docker build -t $IMAGE:latest -t $IMAGE:build-$BUILD_NUMBER .
    docker push $IMAGE:build-$BUILD_NUMBER; docker push $IMAGE:latest
    docker rm -f food101-app
    docker run -d --name food101-app --restart always -p 8000:8000 $IMAGE:build-$BUILD_NUMBER
    echo "model deployed"
else
    echo "model rejected"                          # build still succeeds
```

## Dockerfile

[[Paste Dockerfile, or a screenshot of it]]

The image is `python:3.11-slim` with CPU-only PyTorch 2.7.1 and torchvision 0.22.1,
FastAPI and Uvicorn. `model.pt` and `metrics.json` from the Kaggle run are copied into
`/app/model`, so `GET /accuracy` always describes the model in the image. The container
uses about [[xxx]] MB of RAM (`docker stats`).

`kaggle/kernel-metadata.json`:

```json
[[paste the file with your Kaggle username]]
```

[[Screenshot 6: Docker Hub repository showing the tags latest and build-N]]

[[Screenshot 7: browser or curl showing GET /accuracy JSON, and a POST /predict result]]

## Console log

[[Paste the console output of one complete build (Jenkins → build #N → Console Output),
from "Started by GitHub push" to "model deployed" / "model rejected" and "Finished: SUCCESS".
Shorten repeated polling lines with "...".]]

[[Screenshot 8: Jenkins build history, plus the top or bottom of the console output]]

[[Screenshot 9: Kaggle kernel log showing "GPU count: 2" and the two Tesla T4 lines]]

## Speedup

| Measurement | Value |
|---|---|
| First training run (Kaggle, 2 GPUs, 16 epochs, full train.txt + test) | [[xx.x]] min |
| Retrain (Kaggle, 5 epochs on batch + 30k images + test) | [[xx.x]] min |
| One epoch of train.txt on 1 T4 | [[t1]] s ([[img/s]] img/s) |
| One epoch of train.txt on 2 T4 (DDP) | [[t2]] s ([[img/s]] img/s) |
| Speedup S = t1 / t2 | [[x.xx]]× |
| Parallel efficiency E = S / 2 | [[xx]] % |

The epoch times come from `scripts/run_benchmark.sh`. It runs the same `train.py` with
`MODE = "benchmark"`, warms the file cache, and then times one full epoch on 1 GPU and
then one on 2 GPUs.

**Discussion** (adjust to your numbers):

* **Why the speedup is below 2×.** The speedup is below the ideal 2× because the
  Kaggle machine has only [[4]] CPU cores. The same cores decode and augment JPEGs for
  both GPUs. With two GPUs, the data loader becomes the bottleneck, so part of the
  work cannot be split up (Amdahl's law).
* **Communication cost.** The gradient all-reduce adds communication after every step:
  about 25.6 M parameters, 51 MB in fp16. It goes over PCIe, because T4s have no NVLink.
* **What helped.** The fp16 gradient compression, the larger batch per step and
  normalizing on the GPU all reduce these overheads.
* **Retrain time.** A retrain sees about 31k images instead of 70.7k for 16 epochs, so
  it needs about 7× fewer image passes. It finishes in [[xx]] min instead of [[xx]] min,
  which fits the 40-minute Jenkins timeout.
