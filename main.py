"""
main.py - PhishLite pipeline manager (menu + command line).

    python main.py                          menu
    python main.py all [--quick] [--jobs N]     whole pipeline, unattended (stages 1-8)
    python main.py <stage> [--quick] [--jobs N]   one stage: eda baseline experiments tuning curves
                                                  ensemble evaluation transfer
    python main.py app                      launch the Streamlit GUI (needs stages 6 + 7 done)

--quick runs a small demo version of a stage (separate *_quick output folders). Each stage runs with the
options the report relies on: experiments = all steps, evaluation = --all-models, transfer = --reverse
(forward + reverse direction; reverse is skipped in quick mode). Single-step runs and extra flags are
available by calling the script directly, e.g. `python b_experiments.py scaling`,
`python b_bias_variance.py --force`, `python b_evaluation.py --no-feature-sets`.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# key: (label, script, default arguments, supports --quick)
STAGES = {
    "eda":         ("EDA", "eda.py", [], False),
    "baseline":    ("Part A - baseline (all features, defaults)", "a_baseline.py", [], True),
    "experiments": ("Part B - experiments", "b_experiments.py", ["all"], True),
    "tuning":      ("Part B - tuning", "b_tuning.py", [], True),
    "curves":      ("Part B - bias-variance curves", "b_bias_variance.py", [], True),
    "ensemble":    ("Part B - ensemble", "b_ensemble.py", [], True),
    "evaluation":  ("Part B - final test-set evaluation", "b_evaluation.py", ["--all-models"], True),
    "transfer":    ("Part B - cross-dataset transfer test", "b_transfer.py", ["--reverse"], True),
}
PIPELINE = list(STAGES)                                   # run order of the full pipeline
MENU = {str(i): key for i, key in enumerate(PIPELINE, start=1)}   # "1" -> "eda" ... "8" -> "transfer"


def run_stage(key: str, quick: bool, jobs: int | None) -> bool:
    label, script, args, quick_ok = STAGES[key]
    cmd = [sys.executable, str(ROOT / script), *args]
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


def run_all(quick: bool, jobs: int | None) -> bool:
    t0 = time.time()
    for key in PIPELINE:
        if not run_stage(key, quick, jobs):
            print(f"[stopped] pipeline halted at '{key}'")
            return False
    print(f"\n[done] full pipeline finished in {(time.time() - t0) / 60:.1f} min")
    return True


def run_app() -> bool:
    """Launch the Streamlit GUI. Needs models.joblib from stages 6 + 7. Ctrl+C stops it."""
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py")]
    print(f"\n{'=' * 70}\nPhishLite app (URL-only ensemble)\n{' '.join(cmd)}\n{'=' * 70}")
    try:
        subprocess.run(cmd, cwd=ROOT, check=True)
    except subprocess.CalledProcessError as exc:
        print(f"[fail] app exited {exc.returncode} (is streamlit installed? pip install streamlit)")
        return False
    except KeyboardInterrupt:
        print("[stopped] app")
    return True


def menu() -> None:
    quick, jobs = False, None
    while True:
        print(f"\nPHISHLITE | quick={'ON' if quick else 'off'} | workers={jobs or 'auto'}")
        print(" [1] EDA  [2] Baseline  [3] Experiments  [4] Tuning  [5] Curves")
        print(" [6] Ensemble  [7] Evaluation  [8] Transfer")
        print(" [9] Full pipeline (1-8)   [a] Launch app")
        print(" [s] Settings (quick mode, workers)   [0] Exit")
        c = input("> ").strip().lower()
        if c == "0":
            break
        elif c == "s":
            if input(f"quick mode is {'ON' if quick else 'off'}; toggle? [y/N]: ").strip().lower() in {"y", "yes"}:
                quick = not quick
            raw = input("workers [number, Enter = auto]: ").strip()
            jobs = int(raw) if raw.isdigit() else None
        elif c in MENU:
            run_stage(MENU[c], quick, jobs)
        elif c == "9":
            run_all(quick, jobs)
        elif c == "a":
            run_app()


def main(argv: list[str]) -> int:
    if not argv:
        menu()
        return 0
    target, rest = argv[0].lower(), argv[1:]
    quick = "--quick" in rest
    jobs = int(rest[rest.index("--jobs") + 1]) if "--jobs" in rest and rest.index("--jobs") + 1 < len(rest) else None
    if target == "app":
        return 0 if run_app() else 1
    if target == "all":
        return 0 if run_all(quick, jobs) else 1
    if target in STAGES:
        return 0 if run_stage(target, quick, jobs) else 1
    print(f"Unknown command '{argv[0]}'. Use: all, app, or one of: {', '.join(STAGES)}")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))