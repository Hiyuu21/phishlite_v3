"""main.py - pipeline manager. Every stage: python <script> [--quick]."""
from __future__ import annotations
import os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# key: (label, script, args, supports --quick)
STAGES = {
    "eda":         ("EDA", "eda.py", [], False),
    "baseline":    ("Part A - baseline (all features, defaults)", "a_baseline.py", [], True),
    "experiments": ("Part B - experiments", "b_experiments.py", [], True),
    "tuning":      ("Part B - tuning (reduced set)", "b_tuning.py", [], True),
    "curves":      ("Part B - bias-variance curves", "b_tuning.py", ["--curves"], True),
}

def run_stage(key, quick, jobs, extra=None) -> bool:
    label, script, args, quick_ok = STAGES[key]
    cmd = [sys.executable, str(ROOT / script), *(args if extra is None else extra)]
    if quick and quick_ok:
        cmd.append("--quick")
    env = {**os.environ, **({"PHISH_JOBS": str(jobs)} if jobs else {})}
    print(f"\n{'=' * 70}\n{label}\n{' '.join(cmd)}\n{'=' * 70}")
    t0 = time.time()
    try:
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    except subprocess.CalledProcessError as exc:
        print(f"[fail] {label} exited {exc.returncode} after {time.time() - t0:.0f}s")
        return False
    except KeyboardInterrupt:
        print(f"[interrupted] {label}")
        return False
    print(f"[ok] {label} in {time.time() - t0:.0f}s")
    return True

def menu() -> None:
    quick, jobs = False, None
    while True:
        print(f"\nPHISHLITE | quick={'ON' if quick else 'off'} | workers={jobs or 'auto'}")
        print(" [1] EDA  [2] Baseline  [3] Experiments  [4] Tuning  [5] Curves")
        print(" [6] Full pipeline (1-5)   [q] toggle quick   [j] workers   [0] exit")
        c = input("> ").strip().lower()
        if c == "0":
            break
        elif c == "q":
            quick = not quick
        elif c == "j":
            raw = input("workers [number, Enter = auto]: ").strip()
            jobs = int(raw) if raw.lstrip("-").isdigit() else None
        elif c in {"1", "2", "4", "5"}:
            run_stage({"1": "eda", "2": "baseline", "4": "tuning", "5": "curves"}[c], quick, jobs)
        elif c == "3":
            step = input("step [scaling/collinearity/groups/grouped/reduction/all] (Enter = all): ").strip() or "all"
            run_stage("experiments", quick, jobs, extra=[step])
        elif c == "6":
            for key, extra in [("eda", None), ("baseline", None), ("experiments", ["all"]),
                               ("tuning", None), ("curves", None)]:
                if not run_stage(key, quick, jobs, extra):
                    break

if __name__ == "__main__":
    menu()