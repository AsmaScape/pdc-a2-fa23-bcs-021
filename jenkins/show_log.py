"""Print the last N lines of a Kaggle kernel log (downloaded by `kaggle kernels output`).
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
print(f"---- last {n} lines of the Kaggle log ({logs[0].name}) ----")
print("\n".join(text.splitlines()[-n:]))
print("---- end of Kaggle log ----")
