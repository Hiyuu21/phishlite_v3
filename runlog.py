"""
runlog.py - helper that copies everything printed to the console into a timestamped .log file.

Run:      not run directly; stage scripts use `with run_log(out_dir, "prefix"):`
Requires: standard library only
Outputs:  <out_dir>/<prefix>_<timestamp>.log
"""
from __future__ import annotations

import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


class _Tee:
    """File-like object that writes to several streams (console + log file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for st in self.streams:
            st.write(text)
        return len(text)

    def flush(self):
        for st in self.streams:
            st.flush()


@contextmanager
def run_log(out_dir: Path, prefix: str):
    """Mirror stdout into <out_dir>/<prefix>_<timestamp>.log for the duration of the block."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.log"
    original = sys.stdout
    with open(log_path, "w", encoding="utf-8") as fh:
        sys.stdout = _Tee(original, fh)
        try:
            print(f"Run timestamp : {datetime.now():%Y-%m-%d %H:%M:%S}")
            print(f"Command       : {' '.join(sys.argv)}")
            yield log_path
        finally:
            sys.stdout = original
    print(f"Log saved to  : {log_path.resolve()}")