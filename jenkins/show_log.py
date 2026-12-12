"""Print a short summary of a Kaggle kernel log downloaded by `kaggle kernels output`:
the GPU lines from its start, then the last N time-stamped summary lines of train.py
(inputs, training plan, one line per epoch, test accuracy). Per-step progress and the
metrics.json dump are left out. If the run did not reach "done", the raw end of the log
(e.g. a traceback) is printed as well.
Usage: python3 show_log.py <output dir> [N]"""
import json
import re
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

lines, skip = [], False
for line in text.splitlines():  # drop Kaggle's own nbconvert noise at the end of every log
    if skip:
        skip = False            # the source line printed under a library warning
    elif "dist-packages" in line and "Warning" in line:
        skip = True
    elif "[NbConvertApp]" not in line:
        lines.append(line)

STAMP = re.compile(r"\[\s*[\d.]+ min\]")
gpus = [l for l in lines[:40] if l.startswith("GPU count") or l.lstrip().startswith("GPU ")][:5]
summary = [l for l in lines if STAMP.match(l)
           and not re.search(r"epoch \d+ step \d+|metrics\.json:$", l)]
print(f"---- Kaggle log ({logs[0].name}) ----")
print("\n".join(gpus))
print("\n".join(summary[-n:]))
if not any(l.endswith("] done") for l in summary):
    print(f"---- the run did not finish: last {n} lines of the log ----")
    print("\n".join(lines[-n:]))
print("---- end of Kaggle log ----")
