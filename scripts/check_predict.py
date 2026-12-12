"""Check the running app the way the grader does: GET /accuracy, then POST test
images to /predict and compare. Standard library only.

    python scripts/check_predict.py http://<vm-ip>:8000 kaggle_out/samples

The samples folder (written by the first Kaggle run) holds test.txt images named
<class>__<id>.jpg, so the true label is in the file name.
"""
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

url = sys.argv[1].rstrip("/")
folder = Path(sys.argv[2])

info = json.load(urllib.request.urlopen(url + "/accuracy", timeout=15))
print("GET /accuracy ->", info)
for k in ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"):
    assert k in info, f"missing field {k}"
assert 0 <= info["accuracy"] <= 1, "accuracy must be a fraction"


def predict(path):
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; "
            f"filename=\"{path.name}\"\r\nContent-Type: image/jpeg\r\n\r\n").encode() \
        + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(url + "/predict", data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return json.load(urllib.request.urlopen(req, timeout=60))


files = sorted(folder.glob("*.jpg"))
ok, t0 = 0, time.time()
for p in files:
    truth = p.name.split("__")[0]
    r = predict(p)
    ok += r["label"] == truth
    print(f"{p.name:45s} -> {r['label']:25s} {r['confidence']:.3f} {'OK' if r['label'] == truth else 'X'}")
acc = ok / max(1, len(files))
print(f"\n/predict accuracy on {len(files)} images: {acc:.3f}  (reported {info['accuracy']}), "
      f"{(time.time() - t0) / max(1, len(files)):.2f} s per image")
