#!/usr/bin/env python3
"""Run a benchmark command and record child peak RSS into its JSON output."""
import json
import resource
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[1])
assert sys.argv[2] == "--"
cmd = sys.argv[3:]
p = subprocess.run(cmd)
if p.returncode != 0:
    sys.exit(p.returncode)
# Linux reports ru_maxrss in KiB; macOS reports it in bytes.
scale = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
rss_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / scale
if out.exists():
    d = json.loads(out.read_text())
    d["peak_rss_mb"] = max(float(d.get("peak_rss_mb", 0.0)), rss_mb)
    d["process_peak_rss_mb"] = rss_mb
    out.write_text(json.dumps(d, indent=2) + "\n")
    print(json.dumps(d, indent=2))
else:
    print(json.dumps({"peak_rss_mb": rss_mb}, indent=2))
