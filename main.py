"""
main.py - PhishLite pipeline manager (interactive menu + command line).

Run:      python main.py                              menu
          python main.py list                         show the stages in order
          python main.py all [--from S] [--to S]      run the pipeline (or a slice of it)
          python main.py <stage>                      one stage (see `list`)
          python main.py app                          launch the Streamlit GUI
Options:  --quick = small demo run (*_quick folders); --jobs N = worker processes
Requires: requirements.txt only (each stage script lists its own extras)
Outputs:  none itself; the stages write to reports/ and artifacts/
"""
from __future__ import annotations

import argparse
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
PIPELINE = list(STAGES)                                           # run order of the full pipeline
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


def run_all(quick: bool, jobs: int | None, start: str | None = None, stop: str | None = None) -> bool:
    """Run PIPELINE[start..stop] in order (default: every stage); stop at the first failure."""
    first = PIPELINE.index(start) if start else 0
    last = PIPELINE.index(stop) if stop else len(PIPELINE) - 1
    if first > last:
        print(f"[error] --from '{start}' comes after --to '{stop}' in the pipeline order.")
        return False
    t0 = time.time()
    for key in PIPELINE[first:last + 1]:
        if not run_stage(key, quick, jobs):
            print(f"[stopped] pipeline halted at '{key}'")
            return False
    print(f"\n[done] {PIPELINE[first]} -> {PIPELINE[last]} finished in {(time.time() - t0) / 60:.1f} min")
    return True


def run_app() -> bool:
    """Launch the Streamlit GUI. Needs models.joblib from stages ensemble + evaluation. Ctrl+C stops it."""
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


def list_stages() -> None:
    print(f"{'#':<3} {'stage':<12} {'script':<20} {'--quick':<8} description")
    for i, (key, (label, script, _args, quick_ok)) in enumerate(STAGES.items(), start=1):
        print(f"{i:<3} {key:<12} {script:<20} {'yes' if quick_ok else 'no':<8} {label}")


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


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)          # options shared by `all` and every stage
    common.add_argument("--quick", action="store_true",
                        help="small demo run; outputs go to the *_quick folders (ignored by eda)")
    common.add_argument("--jobs", type=int, metavar="N", help="worker processes (default: config run.jobs, then cores - 2)")

    parser = argparse.ArgumentParser(
        prog="main.py",
        description="PhishLite pipeline manager. Run with no arguments for the interactive menu.",
        epilog="Extra flags for one stage: call its script directly, e.g. python b_experiments.py scaling.",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.add_parser("list", help="show the pipeline stages in run order")
    sub.add_parser("app", help="launch the Streamlit GUI (needs the ensemble and evaluation stages done)")

    p_all = sub.add_parser("all", parents=[common], help="run the whole pipeline, or a slice of it")
    p_all.add_argument("--from", dest="start", choices=PIPELINE, metavar="STAGE", help="first stage to run (default: eda)")
    p_all.add_argument("--to", dest="stop", choices=PIPELINE, metavar="STAGE", help="last stage to run (default: transfer)")

    for key, (label, *_rest) in STAGES.items():
        sub.add_parser(key, parents=[common], help=label)
    return parser


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        menu()
        return 0
    if getattr(args, "jobs", None) is not None and args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.command == "list":
        list_stages()
        return 0
    if args.command == "app":
        return 0 if run_app() else 1
    if args.command == "all":
        return 0 if run_all(args.quick, args.jobs, args.start, args.stop) else 1
    return 0 if run_stage(args.command, args.quick, args.jobs) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))