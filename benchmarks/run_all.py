#!/usr/bin/env python3
"""Single-command local verification runner (`python benchmarks/run_all.py`)."""
from __future__ import annotations
import pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
for script in ("bench_state_and_params.py", "bench_q14_numerics_and_woodbury.py"):
    print(f"=== Running {script} ===", flush=True)
    subprocess.run([sys.executable, str(HERE / script)], check=True)
print("ALL_CORE_BENCHMARKS_PASSED")
