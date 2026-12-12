"""Print the start (python/torch versions, GPU count, GPU names) and the last N lines
of a Kaggle kernel log downloaded by `kaggle kernels output`.
Usage: python3 show_log.py <output dir> [N]"""
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
logs = sorted(out.glob("*.log"))
if not logs:
    print("(no Kaggle log in the output)")
    sys.exit(0)
raw = logs[0].read_text(errors="replace")
try:
    text = "".join(e.get("data", "") for e in json.loads(raw))
except ValueError:
    text = raw
lines = text.splitlines()
start = [l for l in lines[:40] if "GPU" in l or "torch" in l][:6]
print(f"---- Kaggle log ({logs[0].name}): start ----")
print("\n".join(start))
print(f"---- Kaggle log: last {n} lines ----")
print("\n".join(lines[-n:]))
print("---- end of Kaggle log ----")
