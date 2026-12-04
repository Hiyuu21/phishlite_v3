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
    "curves":      ("Part B - bias-variance curves", "b_bias_variance.py", [], True),
    "ensemble":    ("Part B - ensemble", "b_ensemble.py", [], True),
    "evaluation":  ("Part B - final test-set evaluation", "b_evaluation.py", [], True),
    "transfer":    ("Part B - cross-dataset transfer test", "b_transfer.py", [], True),
}

# menu choice -> stage key (choice "3" and "9" are handled separately)
MENU = {"1": "eda", "2": "baseline", "4": "tuning", "5": "curves",
        "6": "ensemble", "7": "evaluation", "8": "transfer"}

# order used by the full pipeline: (stage key, extra args or None for the stage default)
FULL_PIPELINE = [("eda", None), ("baseline", None), ("experiments", ["all"]),
                 ("tuning", None), ("curves", None), ("ensemble", None),
                 ("evaluation", None), ("transfer", None)]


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


def run_final(quick: bool, jobs, all_models: bool = False) -> bool:
    """Unattended shortcut: final test-set evaluation, then cross-dataset transfer test.
    Requires b_ensemble.py to have been run already (models.joblib + metadata.json).
    A failure in one stage does not stop the other; a summary is printed at the end."""
    t0 = time.time()
    results = {
        "evaluation": run_stage("evaluation", quick, jobs, extra=["--all-models"] if all_models else []),
        "transfer": run_stage("transfer", quick, jobs, extra=[]),
    }
    print(f"\n{'=' * 70}\nFINAL SUMMARY ({(time.time() - t0) / 60:.1f} min)")
    for key, ok in results.items():
        print(f"  {'[ok]  ' if ok else '[FAIL]'} {STAGES[key][0]}")
    print("=" * 70)
    return all(results.values())


def ask_yes_no(prompt: str) -> bool:
    return input(f"{prompt} [y/N]: ").strip().lower() in {"y", "yes"}


def menu() -> None:
    quick, jobs = False, None
    while True:
        print(f"\nPHISHLITE | quick={'ON' if quick else 'off'} | workers={jobs or 'auto'}")
        print(" [1] EDA  [2] Baseline  [3] Experiments  [4] Tuning  [5] Curves")
        print(" [6] Ensemble  [7] Evaluation  [8] Transfer")
        print(" [9] Full pipeline (1-8)   [f] Final only (7+8)")
        print(" [q] toggle quick   [j] workers   [0] exit")
        c = input("> ").strip().lower()
        if c == "0":
            break
        elif c == "q":
            quick = not quick
        elif c == "j":
            raw = input("workers [number, Enter = auto]: ").strip()
            jobs = int(raw) if raw.isdigit() else None
        elif c == "3":
            step = input("step [scaling/collinearity/groups/grouped/reduction/all] (Enter = all): ").strip() or "all"
            run_stage("experiments", quick, jobs, extra=[step])
        elif c == "5":
            # --force ignores the cached bv_sweeps.csv (needed after any code or tuning change)
            run_stage("curves", quick, jobs, extra=["--force"] if ask_yes_no("recompute all sweeps (--force)?") else [])
        elif c == "7":
            # --all-models evaluates every tuned model, not only the headline comparison
            run_stage("evaluation", quick, jobs, extra=["--all-models"] if ask_yes_no("include all models (--all-models)?") else [])
        elif c in MENU:
            run_stage(MENU[c], quick, jobs)
        elif c == "f":
            run_final(quick, jobs, ask_yes_no("include all models (--all-models)?"))
        elif c == "9":
            t0 = time.time()
            for key, extra in FULL_PIPELINE:
                if not run_stage(key, quick, jobs, extra):
                    print(f"[stopped] pipeline halted at '{key}'")
                    break
            else:
                print(f"\n[done] full pipeline finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "final":
        # e.g.  python main.py final            |  python main.py final --all-models --jobs 6
        jobs_arg = int(args[args.index("--jobs") + 1]) if "--jobs" in args else None
        ok = run_final("--quick" in args, jobs_arg, "--all-models" in args)
        sys.exit(0 if ok else 1)
    menu()