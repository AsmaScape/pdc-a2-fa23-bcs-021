#!/usr/bin/env python3
"""
PDC Assignment 2 - Food-101 classifier (FA23-BCS-021), Kaggle training script.

The script decides by itself what to do (MODE = "auto"):

  * FIRST RUN  - the checkpoint dataset has no model.pt yet:
                 ImageNet-pretrained ResNet-50, fine-tuned on all of train.txt
                 for FIRST_EPOCHS epochs on both T4 GPUs (DistributedDataParallel).
  * RETRAIN    - the checkpoint dataset already has model.pt:
                 load it and train RETRAIN_EPOCHS more epochs on
                 (rows of the new batch CSV + 30,000 random train.txt images).

Both cases end with top-1 accuracy on test.txt (never trained on) and write
    /kaggle/working/model.pt      weights + class list + first-run facts
    /kaggle/working/metrics.json  what the web app serves at GET /accuracy

MODE = "benchmark" (used by scripts/run_benchmark.sh) instead times one full
epoch on 1 GPU and on 2 GPUs for the speed-up section of the report.

Parallelism: one process per GPU (torch.multiprocessing, NCCL backend), each
process gets a disjoint shard of the data (DistributedSampler), gradients are
all-reduced after every step (compressed to fp16 to halve the traffic),
mixed precision (AMP) and channels_last for the T4 tensor cores.
"""
import csv
import datetime
import json
import math
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

# Keep CUDA uninitialised in the parent process so the per-GPU workers can be forked.
os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torchvision
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision import transforms as T

# ----------------------------------------------------------------- settings
STUDENT_ID = "FA23-BCS-021"
SEED = 3357104                    # from config/FA23-BCS-021.json
TRAIN_FRAC, TEST_FRAC = 0.70, 0.20
MODE = "auto"                     # "auto" or "benchmark"

FIRST_EPOCHS = 16                 # assignment: 15-20 epochs
FIRST_LR = 0.02                   # SGD lr for a global batch of 128 (scaled linearly)
FIRST_WARMUP_EPOCHS = 1
# train_minutes must land in 30-90: after epoch 2 the first run re-plans its epoch count
TIME_BUDGET_MIN = 75              # projected longer  -> fewer epochs (not below MIN_EPOCHS)
TIME_TARGET_MIN = 40              # projected shorter -> more epochs (not above MAX_EPOCHS)
MIN_EPOCHS, MAX_EPOCHS = 12, 20
REQUIRE_TWO_GPUS = True           # first run refuses to train without T4 x2 (gpus must be 2)

RETRAIN_EPOCHS = 5
RETRAIN_LR = 0.002
RETRAIN_EXTRA = 30000             # random train.txt images mixed into every retrain

BATCH_PER_GPU = 64
LABEL_SMOOTHING = 0.1
IMG_SIZE, RESIZE = 224, 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
N_SAMPLE_IMAGES = 40              # a few test images copied to the output for checking /predict

DRY = os.environ.get("PDC_DRY_RUN") == "1"   # tiny CPU run for testing the code locally
INPUT = Path(os.environ.get("PDC_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("PDC_WORK", "/kaggle/working"))
TMP = Path(os.environ.get("PDC_TMP", "/tmp/pdc"))
T0 = time.time()


def log(*args):
    print(f"[{(time.time() - T0) / 60:6.2f} min]", *args, flush=True)


# ------------------------------------------------- split (same as split.py)
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):                  # all 1000 images per class
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)        # stratified, deterministic
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ------------------------------------------------------- find the inputs
def scan_inputs():
    """Find the Food-101 root (has meta/ and images/), any model.pt (checkpoint
    dataset) and any batch CSV (header image_id,label) under /kaggle/input.
    Found by content, so it works whatever the mount paths look like."""
    food, ckpts, batches = None, [], []
    for dirpath, dirnames, filenames in os.walk(INPUT):
        d = Path(dirpath)
        depth = len(d.relative_to(INPUT).parts)
        # never walk the 101,000 images; stay shallow
        dirnames[:] = [x for x in sorted(dirnames) if x != "images" and depth < 6]
        if food is None and d.name == "meta" and "classes.txt" in filenames \
                and (d.parent / "images").is_dir():
            food = d.parent
        for f in filenames:
            p = d / f
            if f == "model.pt":
                ckpts.append(p)
            elif f.lower().endswith(".csv"):
                try:
                    with open(p, encoding="utf-8-sig") as fh:
                        head = fh.readline().strip().lower().replace(" ", "")
                except OSError:
                    continue
                if {"image_id", "label"} <= set(head.split(",")):
                    batches.append(p)
    return food, ckpts, sorted(batches, key=lambda p: p.name)


def show_input_tree():
    for dirpath, dirnames, filenames in os.walk(INPUT):
        d = Path(dirpath)
        depth = len(d.relative_to(INPUT).parts)
        dirnames[:] = [x for x in sorted(dirnames) if x != "images" and depth < 4]
        print("  " * depth + f"{d.name}/  ({len(filenames)} files)")


def read_batches(paths, food, cidx, test_set):
    rows, names = [], []
    for p in paths:
        ok = bad = 0
        with open(p, newline="", encoding="utf-8-sig") as fh:
            for raw in csv.DictReader(fh):
                r = {(k or "").strip().lower(): (v or "").strip() for k, v in raw.items()}
                iid = r.get("image_id", "")
                if iid.endswith(".jpg"):
                    iid = iid[:-4]
                label = r.get("label", "")           # always take the class from `label`
                if label not in cidx or iid in test_set or \
                        not (food / "images" / f"{iid}.jpg").exists():
                    bad += 1
                    continue
                rows.append((iid, cidx[label]))
                ok += 1
        names.append(p.stem)
        log(f"batch {p.name}: {ok} usable rows, {bad} skipped")
    return rows, names


def gpu_names():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                             timeout=60).stdout
    except Exception:
        return []
    return [l.strip() for l in out.splitlines() if l.startswith("GPU ")]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --------------------------------------------------------------- data
class FoodImages(Dataset):
    def __init__(self, root, items, tf):
        self.root, self.items, self.tf = Path(root) / "images", items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        iid, y = self.items[i]
        with Image.open(self.root / f"{iid}.jpg") as im:
            x = self.tf(im.convert("RGB"))
        return x, y


# uint8 tensors leave the workers; normalisation happens on the GPU (less CPU work)
TRAIN_TF = T.Compose([T.RandomResizedCrop(IMG_SIZE, scale=(0.3, 1.0)),
                      T.RandomHorizontalFlip(), T.PILToTensor()])
TEST_TF = T.Compose([T.Resize(RESIZE), T.CenterCrop(IMG_SIZE), T.PILToTensor()])


def build_model(num_classes, pretrained):
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = torchvision.models.resnet50(weights=w)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def n_workers(world):
    if DRY:
        return 1
    return max(2, (os.cpu_count() or 4) // world + 1)


# ------------------------------------------------- per-GPU worker process
def worker(rank, world, job):
    use_cuda = job["use_cuda"]
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(job["port"])
    if use_cuda:
        torch.cuda.set_device(rank)
    else:
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // world))
    dist.init_process_group("nccl" if use_cuda else "gloo", rank=rank, world_size=world,
                            timeout=datetime.timedelta(minutes=20))
    dev = torch.device("cuda", rank) if use_cuda else torch.device("cpu")
    torch.manual_seed(SEED + rank)
    torch.backends.cudnn.benchmark = True
    try:
        result = train_and_test(rank, world, dev, job)
        if rank == 0:
            Path(job["result_path"]).write_text(json.dumps(result))
    finally:
        dist.barrier()
        dist.destroy_process_group()


def train_and_test(rank, world, dev, job):
    use_cuda = job["use_cuda"]
    say = (lambda *a: log(*a)) if rank == 0 else (lambda *a: None)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1) * 255

    def prep(x):
        x = (x.to(dev, non_blocking=True).float() - mean) / std
        return x.contiguous(memory_format=torch.channels_last)

    model = build_model(len(job["classes"]), job["pretrained"])
    if job["init_state"] is not None:
        model.load_state_dict(job["init_state"])
    model = model.to(dev, memory_format=torch.channels_last)
    ddp = DDP(model, device_ids=[rank] if use_cuda else None)
    if use_cuda and world > 1:
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
        ddp.register_comm_hook(None, default_hooks.fp16_compress_hook)

    decay, no_decay = [], []
    for p in model.parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    base_lr = job["lr"] * world * BATCH_PER_GPU / 128
    opt = torch.optim.SGD([{"params": decay, "weight_decay": 1e-4},
                           {"params": no_decay, "weight_decay": 0.0}],
                          lr=base_lr, momentum=0.9, nesterov=True)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    bs = job.get("batch", BATCH_PER_GPU)
    ds = FoodImages(job["food"], job["train_items"], TRAIN_TF)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True,
                                 seed=SEED, drop_last=True)
    nw = n_workers(world)
    dl = DataLoader(ds, batch_size=bs, sampler=sampler, num_workers=nw,
                    pin_memory=use_cuda, drop_last=True, persistent_workers=nw > 0,
                    prefetch_factor=4 if nw > 0 else None)
    steps_per_epoch = len(dl)
    epochs = job["epochs"]
    warmup = int(job["warmup_epochs"] * steps_per_epoch)
    say(f"training: {len(ds)} images, {world} process(es) x batch {bs}, "
        f"{steps_per_epoch} steps/epoch, {epochs} epochs, base lr {base_lr:.4f}, "
        f"{nw} loader workers per process")

    def lr_at(step, total):
        if step < warmup:
            return base_lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total - warmup)
        return base_lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    epoch_secs, step, ep = [], 0, 0
    while ep < epochs:
        ddp.train()
        sampler.set_epoch(ep)
        if use_cuda:
            torch.cuda.synchronize()
        t_ep = time.time()
        stats = torch.zeros(3, device=dev, dtype=torch.float64)   # loss sum, correct, seen
        seen = 0
        for i, (x, y) in enumerate(dl):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, epochs * steps_per_epoch)
            x, y = prep(x), y.to(dev, non_blocking=True)
            with torch.autocast(device_type="cuda" if use_cuda else "cpu",
                                dtype=torch.float16, enabled=use_cuda):
                out = ddp(x)
                loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            stats[0] += loss.detach().double() * len(y)       # stays on the GPU, no sync
            stats[1] += (out.argmax(1) == y).sum()
            seen += len(y)
            if rank == 0 and (i + 1) % 100 == 0:
                rate = (i + 1) * bs * world / (time.time() - t_ep)
                say(f"  epoch {ep + 1} step {i + 1}/{steps_per_epoch} "
                    f"loss {loss.item():.3f} lr {opt.param_groups[0]['lr']:.5f} "
                    f"{rate:.0f} img/s")
        if use_cuda:
            torch.cuda.synchronize()
        secs = time.time() - t_ep
        epoch_secs.append(round(secs, 1))
        stats[2] = seen
        dist.all_reduce(stats)
        say(f"epoch {ep + 1}/{epochs}: {secs:.0f} s, train loss "
            f"{stats[0].item() / stats[2].item():.3f}, train acc "
            f"{stats[1].item() / stats[2].item():.4f}, "
            f"{stats[2].item() / secs:.0f} img/s")
        ep += 1

        # first run only: keep the whole run (incl. test, ~3 min) inside the 30-90 min band
        if job.get("budget_min") and ep == 2 and epochs > 2:
            t = torch.tensor([secs / 60], device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            per = t.item()                                       # minutes per epoch
            elapsed = (time.time() - job["t0"]) / 60
            projected = elapsed + (epochs - ep) * per + 3
            plan = epochs
            if projected > TIME_BUDGET_MIN:
                plan = max(MIN_EPOCHS, ep + int((TIME_BUDGET_MIN - 3 - elapsed) / per))
            elif projected < TIME_TARGET_MIN:
                plan = min(MAX_EPOCHS, ep + math.ceil((TIME_TARGET_MIN - 3 - elapsed) / per))
            say(f"time plan: {per:.2f} min/epoch, projected {projected:.0f} min "
                f"for {epochs} epochs -> {plan} epochs")
            new = torch.tensor([plan], device=dev)
            dist.broadcast(new, 0)
            if int(new.item()) != epochs:
                say(f"time budget: {epochs} -> {int(new.item())} epochs")
                epochs = int(new.item())

    result = {"epoch_seconds": epoch_secs, "epochs": epochs,
              "images_per_epoch": steps_per_epoch * bs * world}
    if not job["test_items"]:
        return result

    # ---- top-1 accuracy on test.txt, every process tests its own shard
    shard = job["test_items"][rank::world]
    tdl = DataLoader(FoodImages(job["food"], shard, TEST_TF), batch_size=128,
                     num_workers=nw, pin_memory=use_cuda)
    model.eval()
    correct = torch.zeros(2, device=dev, dtype=torch.long)
    t_test = time.time()
    with torch.inference_mode():
        for x, y in tdl:
            with torch.autocast(device_type="cuda" if use_cuda else "cpu",
                                dtype=torch.float16, enabled=use_cuda):
                pred = model(prep(x)).argmax(1)
            correct[0] += (pred.cpu() == y).sum().item()
            correct[1] += len(y)
    dist.all_reduce(correct)
    acc = correct[0].item() / correct[1].item()
    say(f"TEST top-1 accuracy: {acc:.4f} ({correct[0].item()}/{correct[1].item()}), "
        f"{time.time() - t_test:.0f} s")
    result.update(accuracy=acc, test_images=int(correct[1].item()))

    if rank == 0:
        sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        torch.save(sd, job["state_path"])
    return result


def launch(world, job):
    job["port"] = free_port()
    job["result_path"] = str(TMP / f"result_{job['port']}.json")
    log(f"starting {world} worker process(es)")
    mp.start_processes(worker, args=(world, job), nprocs=world, join=True,
                       start_method="fork")
    return json.loads(Path(job["result_path"]).read_text())


# ------------------------------------------------------------- the runs
def first_run(food, classes, train_items, test_items, ngpu, use_cuda):
    log("=== FIRST RUN: ImageNet-pretrained ResNet-50 on all of train.txt ===")
    if use_cuda and ngpu < 2 and REQUIRE_TWO_GPUS:
        raise SystemExit("ERROR: only %d GPU visible. Select the 'GPU T4 x2' accelerator "
                         "(kaggle kernels push --accelerator ...) and run again." % ngpu)
    world = ngpu if use_cuda else 2
    if not DRY:
        torchvision.models.ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=False)
        log("ImageNet weights downloaded")
    job = dict(food=str(food), classes=classes, train_items=train_items,
               test_items=test_items, epochs=FIRST_EPOCHS if not DRY else 2,
               lr=FIRST_LR, warmup_epochs=FIRST_WARMUP_EPOCHS if not DRY else 0,
               pretrained=not DRY, init_state=None, use_cuda=use_cuda,
               budget_min=None if DRY else TIME_BUDGET_MIN, t0=T0,
               state_path=str(TMP / "state.pt"), batch=BATCH_PER_GPU if not DRY else 4)
    res = launch(world, job)
    minutes = round((time.time() - T0) / 60, 1)
    first = {"gpus": world, "train_minutes": minutes}
    details = {"mode": "first", "run_minutes": minutes, "gpus_used": world, **res}
    finish(classes, res["accuracy"], "none", first, details)
    # handy extras: the split and a few test images to check /predict against
    (WORK / "splits").mkdir(exist_ok=True)
    (WORK / "splits" / "train.txt").write_text("\n".join(i for i, _ in train_items))
    (WORK / "splits" / "test.txt").write_text("\n".join(i for i, _ in test_items))
    samples = WORK / "samples"
    samples.mkdir(exist_ok=True)
    for iid, _ in random.Random(SEED).sample(test_items, min(N_SAMPLE_IMAGES, len(test_items))):
        cls, name = iid.split("/")
        (samples / f"{cls}__{name}.jpg").write_bytes((food / "images" / f"{iid}.jpg").read_bytes())


def retrain(food, classes, train_items, test_items, ckpt_path, batch_paths, ngpu, use_cuda):
    log(f"=== RETRAIN: continuing from {ckpt_path} ===")
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("classes") != classes:
        raise SystemExit("ERROR: class list in model.pt does not match Food-101")
    first = ckpt.get("first_run")
    if not first:                                  # fall back to a metrics.json next to it
        m = json.loads((ckpt_path.parent / "metrics.json").read_text())
        first = {"gpus": m["gpus"], "train_minutes": m["train_minutes"]}
    log(f"previous model: accuracy {ckpt.get('accuracy')}, "
        f"trained_on_batch {ckpt.get('trained_on_batch')}, first run {first}")

    cidx = {c: i for i, c in enumerate(classes)}
    test_set = {i for i, _ in test_items}
    batch_rows, names = read_batches(batch_paths, food, cidx, test_set)
    if names:
        batch_name = names[-1] if len(names) == 1 else "+".join(names)
    else:
        log("WARNING: no batch CSV found in the inputs; retraining on train.txt images only")
        batch_name = ckpt.get("trained_on_batch", "none")
    rng = random.Random(int(time.time()))
    extra = rng.sample(train_items, min(RETRAIN_EXTRA if not DRY else 40, len(train_items)))
    items = batch_rows + extra
    log(f"retrain set: {len(batch_rows)} batch rows + {len(extra)} train.txt images "
        f"= {len(items)}")

    if use_cuda and ngpu < 2:
        log(f"WARNING: only {ngpu} GPU visible, retraining on {ngpu} GPU")
    world = ngpu if use_cuda else 2
    job = dict(food=str(food), classes=classes, train_items=items, test_items=test_items,
               epochs=RETRAIN_EPOCHS if not DRY else 1, lr=RETRAIN_LR, warmup_epochs=0,
               pretrained=False, init_state=ckpt["state_dict"], use_cuda=use_cuda,
               budget_min=None, t0=T0, state_path=str(TMP / "state.pt"),
               batch=BATCH_PER_GPU if not DRY else 4)
    res = launch(world, job)
    minutes = round((time.time() - T0) / 60, 1)
    details = {"mode": "retrain", "retrain_minutes": minutes, "gpus_used": world,
               "previous_accuracy": ckpt.get("accuracy"), "batch_rows": len(batch_rows),
               "extra_train_images": len(extra), **res}
    finish(classes, res["accuracy"], batch_name, first, details)


def finish(classes, acc, batch_name, first, details):
    sd = torch.load(TMP / "state.pt", map_location="cpu", weights_only=True)
    acc = round(float(acc), 4)
    torch.save({"arch": "resnet50", "classes": classes, "img_size": IMG_SIZE,
                "resize": RESIZE, "mean": list(MEAN), "std": list(STD),
                "accuracy": acc, "trained_on_batch": batch_name,
                "first_run": first, "state_dict": sd}, WORK / "model.pt")
    metrics = {
        "accuracy": acc,
        "model_version": "kaggle-" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M"),
        "trained_on_batch": batch_name,
        "gpus": int(first["gpus"]),
        "train_minutes": float(first["train_minutes"]),
        "student_id": STUDENT_ID,
        "details": details,
    }
    (WORK / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log("metrics.json:\n" + json.dumps(metrics, indent=2))
    log(f"wrote {WORK / 'model.pt'} ({(WORK / 'model.pt').stat().st_size / 1e6:.0f} MB)")


def benchmark(food, classes, train_items, ngpu, use_cuda):
    """One full epoch on 1 GPU and one on 2 GPUs (same code, same data)."""
    from concurrent.futures import ThreadPoolExecutor
    log("=== BENCHMARK: epoch time on 1 GPU vs 2 GPUs ===")
    if not DRY:
        torchvision.models.ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=False)

    def read(iid):                       # warm the page cache so both runs read from RAM
        return len((food / "images" / f"{iid}.jpg").read_bytes())
    with ThreadPoolExecutor(16) as ex:
        total = sum(ex.map(read, [i for i, _ in train_items], chunksize=256))
    log(f"page cache warmed: {total / 1e9:.2f} GB")

    worlds = [1, 2] if (ngpu >= 2 or not use_cuda) else [1]
    out = {}
    for world in worlds:
        job = dict(food=str(food), classes=classes, train_items=train_items, test_items=[],
                   epochs=1, lr=FIRST_LR, warmup_epochs=0, pretrained=not DRY,
                   init_state=None, use_cuda=use_cuda, budget_min=None, t0=T0,
                   state_path=str(TMP / "state.pt"), batch=BATCH_PER_GPU if not DRY else 4)
        res = launch(world, job)
        out[f"{world}_gpu"] = {"epoch_seconds": res["epoch_seconds"][0],
                               "images": res["images_per_epoch"],
                               "images_per_second": round(res["images_per_epoch"]
                                                          / res["epoch_seconds"][0], 1)}
        log(f"{world} GPU(s): one epoch = {res['epoch_seconds'][0]:.1f} s")
    if "2_gpu" in out:
        s = out["1_gpu"]["epoch_seconds"] / out["2_gpu"]["epoch_seconds"]
        out["speedup"] = round(s, 3)
        out["efficiency"] = round(s / 2, 3)
        log(f"speed-up 2 vs 1 GPU = {s:.2f}x, parallel efficiency = {s / 2:.0%}")
    out["gpu_names"] = gpu_names()
    (WORK / "bench.json").write_text(json.dumps(out, indent=2))
    log("bench.json:\n" + json.dumps(out, indent=2))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    names = gpu_names()
    ngpu = len(names)
    use_cuda = ngpu > 0 and not DRY
    log(f"python {sys.version.split()[0]}, torch {torch.__version__}, "
        f"torchvision {torchvision.__version__}, CPUs {os.cpu_count()}")
    print(f"GPU count: {ngpu}", flush=True)
    for n in names:
        print("  " + n, flush=True)

    food, ckpts, batch_paths = scan_inputs()
    if food is None:
        show_input_tree()
        raise SystemExit("ERROR: Food-101 (meta/ + images/) not found under " + str(INPUT))
    log(f"Food-101 root: {food}")
    log(f"checkpoint(s): {[str(p) for p in ckpts] or 'none'}")
    log(f"batch CSV(s):  {[str(p) for p in batch_paths] or 'none'}")

    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    log(f"split: train={len(train_ids)} test={len(test_ids)} classes={len(classes)}")
    if not DRY:
        assert len(classes) == 101 and len(train_ids) == 70700 and len(test_ids) == 20200
    train_items = [(i, cidx[i.split("/")[0]]) for i in train_ids]
    test_items = [(i, cidx[i.split("/")[0]]) for i in test_ids]

    if MODE == "benchmark":
        benchmark(food, classes, train_items, ngpu, use_cuda)
    elif ckpts:
        retrain(food, classes, train_items, test_items, ckpts[0], batch_paths, ngpu, use_cuda)
    else:
        first_run(food, classes, train_items, test_items, ngpu, use_cuda)
    log("done")


if __name__ == "__main__":
    main()
