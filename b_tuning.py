"""
b_tuning.py - Optuna hyperparameter tuning with optional subsampling (config tuning.rows_search; null = all train rows), fixed-patience
early stopping, full-data 5-fold confirmation, and OOF threshold tuning.

Usage:
    python b_tuning.py                              # tune all models (full budget)
    python b_tuning.py --quick                      # fast demo run

Parallelism: when more than one worker is available (config run.jobs, or `main.py ... --jobs N`; default cores - 2), each model is tuned in its own process (inner threads of CatBoost / LightGBM /
k-NN are divided so cores are not oversubscribed). PyTorch models (MLP, TabNet) run one at a time
afterwards when a CUDA GPU is present, so they never fight over GPU memory.
Every run writes a log to <tuning_dir>/logs/; the only table kept as a file is tuning_results.csv.

Model names: lr, lsvm, knn, svm, catboost (cb), lgb, mlp, tn

ASSUMPTIONS & DESIGN NOTES (stated upfront for demo clarity):
1. Strict train-only isolation: get_data() still returns (X_train, y_train, X_val, y_val) so
   b_ensemble.py stays 100% compatible, but this script NEVER reads X_val, y_val, or X_test.
   Consequently, Val_* columns are omitted from <tuning_dir>/tuning_results.csv.
2. Backward compatibility: TabNetSklearn keeps its exact class name and default arguments so
   existing joblib artifacts (app.py) unpickle cleanly. Best_params stores pure JSON-safe
   values loadable by params_from_text() and pipeline_for(name, params).
3. Output paths: all outputs go to <tuning_dir>/ (or <tuning_dir>_quick/ with --quick), as
   configured in config.yaml. (Note: b_ensemble.py imports RESULTS_FILE from this module.)
4. Optuna pruning sign: our study maximizes NEGATIVE log-loss (TUNE_METRIC = 'LogLoss'; 
   PR-AUC is the later model-selection metric in b_ensemble.py), and early stopping also tracks validation
   log-loss (lower is better). We report NEGATIVE smoothed log-loss to Optuna so MedianPruner
   correctly prunes high-loss (bad) trials instead of low-loss (good) trials.
5. scikit-learn >= 1.8 LogisticRegression: newer sklearn deprecates `penalty=` in favor of
   `l1_ratio=` (0.0=L2, 1.0=L1, 0<r<1=elasticnet). We map penalty -> l1_ratio automatically
   when sklearn >= 1.8 while still recording the categorical option in the trial log.
6. TabNet early stopping deviation: unlike MLP/LGBM where all folds step together in one
   loop, TabNet uses its built-in per-fold early stopping (patience=20, max_epochs=150) on each
   fold's validation split, and we record the median best epoch across folds.
7. CatBoost early stopping: candidate configurations train up to 2,000 iterations with an
   80-iteration validation patience; the median best iteration is retained for confirmation.
8. LightGBM GOSS support: tested once via a tiny 2-tree smoke fit; included only if supported
   cleanly by the installed LightGBM build (forcing subsample=1.0 when boosting_type="goss").
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from b_experiments import all_metrics, build, false_positive_rate, make_cv
from load import RUN, CFG, RANDOM_SEED, get_jobs, load_dataset, stage_dir, train_val_test  # noqa: F401
from runlog import run_log

warnings.filterwarnings("ignore", category=ConvergenceWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# --------------------------------------------------------------------------- #
# SETTINGS (config-driven via config.yaml)
# --------------------------------------------------------------------------- #
FEATURES_FILE = CFG["paths"]["features_final"]
OUT_DIR = Path(CFG["paths"]["tuning_dir"])
RESULTS_FILE = OUT_DIR / "tuning_results.csv"

ORDER = [
    "Logistic Regression", "Linear SVM",
    "k-NN", "SVM",
    "CatBoost", "LightGBM",
    "MLP", "TabNet",
]

ROWS_SEARCH = dict(CFG["tuning"]["rows_search"])
TRIAL_BUDGET = {k: int(v) for k, v in CFG["tuning"]["trial_budget"].items()}
TIMEOUT_SEC = {k: int(v) for k, v in CFG["tuning"]["timeout_sec"].items()}

ALIASES = {
    "lr": "Logistic Regression",
    "lsvm": "Linear SVM",
    "knn": "k-NN",
    "svm": "SVM",
    "cb": "CatBoost",
    "lgb": "LightGBM",
    "mlp": "MLP",
    "tn": "TabNet",
}

N_STARTUP_TRIALS = int(CFG["tuning"]["n_startup_trials"])
STAGNATION_PATIENCE = int(CFG["tuning"]["stagnation_patience"])
SEARCH_FOLDS = int(CFG["cv"]["search_folds"])
CONFIRM_FOLDS = int(CFG["cv"]["confirm_folds"])
EARLY_STOP_TOL = float(CFG["tuning"]["early_stop_tol"])

THRESHOLDS = np.unique(np.concatenate([
    np.round(np.arange(0.05, 0.96, 0.05), 2),
    np.logspace(-6, -1, 11),
    1 - np.logspace(-6, -1, 11),
]))

# Numeric search bounds used to warn if the winning parameter sits at an edge.
NUMERIC_BOUNDS = {
    "Logistic Regression": {"C": (1e-4, 1e6), "l1_ratio": (0.1, 0.9)},
    "Linear SVM": {"estimator__C": (1e-3, 100.0)},
    "k-NN": {"n_neighbors": (1, 50)},
    "SVM": {"C": (1e-2, 1e4), "gamma": (1e-4, 1.0), "degree": (2, 3)},
    "CatBoost": {
        "depth": (4, 10), "learning_rate": (0.01, 0.2),
        "l2_leaf_reg": (1.0, 30.0), "random_strength": (0.001, 10.0),
    },
    "LightGBM": {
        "learning_rate": (0.01, 0.2), "num_leaves": (15, 511),
        "min_child_samples": (5, 100), "subsample": (0.5, 1.0),
        "colsample_bytree": (0.5, 1.0), "reg_alpha": (1e-8, 10.0),
        "reg_lambda": (1e-8, 10.0),
    },
    "MLP": {"alpha": (1e-6, 1e-1), "momentum": (0.0, 0.95), "max_iter": (50, 500)},
    "TabNet": {
        "n_steps": (2, 6), "gamma": (1.0, 2.0),
        "lambda_sparse": (1e-6, 1e-2), "weight_decay": (1e-6, 1e-2),
        "momentum": (0.0, 0.95), "n_d": (16, 256),
    },
}

_SKLEARN_VER = tuple(int(p) for p in sklearn.__version__.split(".")[:2])
_TOLD = set()
_GOSS_OK = None

TUNE_METRIC = 'LogLoss'   # fitting criterion; PR-AUC is the selection criterion

# Enqueued as Trial 0 so Optuna always evaluates the library-default configuration
DEFAULT_TRIALS = {
    "Logistic Regression": {"C": 1.0, "solver_penalty": "lbfgs_l2", "class_weight": None},
    "Linear SVM": {
        "C": 1.0, "penalty": "l2", "loss": "squared_hinge",
        "class_weight": None, "calib_method": "sigmoid",
    },
    "k-NN": {"n_neighbors": 5, "weights": "uniform", "metric": "euclidean"},
    "SVM": {"kernel": "rbf", "C": 1.0, "class_weight": None, "gamma": 1.0 / 60},
    "CatBoost": {
        "depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 3.0,
        "random_strength": 1.0, "bagging_temperature": 1.0, "border_count": 254,
    },
    "LightGBM": {
        "boosting_type": "gbdt", "learning_rate": 0.1, "num_leaves": 31,
        "min_child_samples": 20, "colsample_bytree": 1.0,
        "reg_alpha": 1e-8, "reg_lambda": 1e-8, "class_weight": None,
        "extra_trees": False, "subsample": 1.0,
    },
    "MLP": {
        "solver": "adam", "hidden_layer_sizes": "128_64", "activation": "relu",
        "alpha": 1e-4, "batch_size": 256, "max_iter": 200, "lr_adam": 1e-3,
    },
    "TabNet": {
        "optimizer": "Adam", "n_d": 16, "n_steps": 3, "gamma": 1.3,
        "lambda_sparse": 1e-3, "batch_size": 1024, "mask_type": "sparsemax", "lr_adam": 0.02,
    },
}


# --------------------------------------------------------------------------- #
# TabNet scikit-learn wrapper (same class name for app.py joblib unpickling)
# --------------------------------------------------------------------------- #
class TabNetSklearn(ClassifierMixin, BaseEstimator):
    """Scikit-learn wrapper around pytorch-tabnet supporting Adam, AdamW, and SGD.

    When eval_set is provided (inside CV), TabNet uses that fold's validation split
    for early stopping. When eval_set is None (final fit in b_ensemble.py), it holds
    out 10% of the training rows internally so nothing leaks.
    """

    def __init__(
        self,
        n_d=16,
        n_steps=3,
        gamma=1.3,
        lambda_sparse=1e-3,
        lr=0.02,
        optimizer="Adam",
        weight_decay=0.0,
        momentum=0.9,
        mask_type="sparsemax",
        batch_size=1024,
        max_epochs=150,
        patience=20,
        seed=RANDOM_SEED,
    ):
        self.n_d = n_d
        self.n_steps = n_steps
        self.gamma = gamma
        self.lambda_sparse = lambda_sparse
        self.lr = lr
        self.optimizer = optimizer
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.mask_type = mask_type
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed

    def _build_optimizer(self):
        import torch
        name = str(self.optimizer)
        if name == "Adam":
            return torch.optim.Adam, {"lr": float(self.lr)}
        if name == "AdamW":
            return torch.optim.AdamW, {"lr": float(self.lr), "weight_decay": float(self.weight_decay)}
        if name == "SGD":
            return torch.optim.SGD, {"lr": float(self.lr), "momentum": float(self.momentum)}
        raise ValueError(f"Unsupported TabNet optimizer: {self.optimizer}")

    def fit(self, X, y, eval_set=None):
        from pytorch_tabnet.tab_model import TabNetClassifier

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if eval_set is None:
            X_fit, X_stop, y_fit, y_stop = train_test_split(
                X, y, test_size=0.1, stratify=y, random_state=self.seed
            )
        else:
            X_fit, y_fit = X, y
            X_stop = np.asarray(eval_set[0], dtype=np.float32)
            y_stop = np.asarray(eval_set[1], dtype=np.int64)

        opt_fn, opt_params = self._build_optimizer()
        # Guard batch_size so small quick-mode folds never fail inside TabNet.
        eff_bs = min(int(self.batch_size), max(64, len(X_fit) // 2))
        eff_vbs = min(128, eff_bs)

        self.model_ = TabNetClassifier(
            n_d=int(self.n_d),
            n_a=int(self.n_d),
            n_steps=int(self.n_steps),
            gamma=float(self.gamma),
            lambda_sparse=float(self.lambda_sparse),
            optimizer_fn=opt_fn,
            optimizer_params=opt_params,
            mask_type=str(self.mask_type),
            seed=int(self.seed),
            device_name=TORCH_DEVICE,
            verbose=0,
        )
        self.model_.fit(
            X_fit,
            y_fit,
            eval_set=[(X_stop, y_stop)],
            eval_metric=["logloss"],
            max_epochs=int(self.max_epochs),
            patience=int(self.patience),
            batch_size=eff_bs,
            virtual_batch_size=eff_vbs,
        )
        self.best_epoch_ = int(getattr(self.model_, "best_epoch", 0)) + 1
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=np.float32))

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=np.float32))


# --------------------------------------------------------------------------- #
# Wrapping MLP and TabNet into GPU parallelization if cuda available
# --------------------------------------------------------------------------- #

# PHISH_INNER_JOBS is set by the parent when several models are tuned at once (avoids oversubscription)
CPU_JOBS = int(os.environ.get("PHISH_INNER_JOBS", max(1, (os.cpu_count() or 2) - 2)))

def detect_torch_device() -> str:
    """Use CUDA for PyTorch models (MLP, TabNet) when available; else fall back to CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        torch.set_num_threads(CPU_JOBS)
    except ImportError:
        pass
    return "cpu"

TORCH_DEVICE = detect_torch_device()
print(f"Hardware -> PyTorch device: {TORCH_DEVICE} | CPU fallback workers: {CPU_JOBS}")


class MLPSklearn(ClassifierMixin, BaseEstimator):
    """GPU-accelerated PyTorch MLP with the same parameter names as sklearn's MLPClassifier.
    Supports 1-epoch partial_fit() for the fixed-patience CV loop and full fit() for b_ensemble.py."""

    def __init__(
        self,
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate_init=1e-3,
        momentum=0.9,
        nesterovs_momentum=True,
        max_iter=200,
        early_stopping=False,
        random_state=RANDOM_SEED,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.batch_size = batch_size
        self.learning_rate_init = learning_rate_init
        self.momentum = momentum
        self.nesterovs_momentum = nesterovs_momentum
        self.max_iter = max_iter
        self.early_stopping = early_stopping
        self.random_state = random_state

    def _init_net(self, in_features: int):
        import torch
        import torch.nn as nn

        dev = torch.device(TORCH_DEVICE)
        torch.manual_seed(int(self.random_state))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(self.random_state))

        act_cls = nn.ReLU if self.activation == "relu" else nn.Tanh
        sizes = self.hidden_layer_sizes
        if isinstance(sizes, int):
            sizes = (sizes,)

        layers = []
        prev = in_features
        for h in sizes:
            layers.extend([nn.Linear(prev, int(h)), act_cls()])
            prev = int(h)
        layers.append(nn.Linear(prev, 1))

        self.net_ = nn.Sequential(*layers).to(dev)
        self.loss_fn_ = nn.BCEWithLogitsLoss()
        self.rng_ = torch.Generator(device=dev).manual_seed(int(self.random_state))

        if self.solver == "adam":
            self.opt_ = torch.optim.Adam(
                self.net_.parameters(),
                lr=float(self.learning_rate_init),
                weight_decay=float(self.alpha),
            )
        else:
            # PyTorch raises an error if nesterov=True when momentum == 0.0
            mom = float(self.momentum)
            self.opt_ = torch.optim.SGD(
                self.net_.parameters(),
                lr=float(self.learning_rate_init),
                momentum=mom,
                nesterov=bool(self.nesterovs_momentum and mom > 0.0),
                weight_decay=float(self.alpha),
            )
        self.classes_ = np.array([0, 1])

    def _train_one_epoch(self, X_t, y_t):
        import torch

        self.net_.train()
        n = X_t.shape[0]
        bs = min(int(self.batch_size), n)
        perm = torch.randperm(n, generator=self.rng_, device=X_t.device)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            self.opt_.zero_grad(set_to_none=True)
            loss = self.loss_fn_(self.net_(X_t[idx]).squeeze(-1), y_t[idx])
            loss.backward()
            self.opt_.step()

    def partial_fit(self, X, y, classes=None):
        """Run exactly 1 epoch. Accepts either NumPy arrays or pre-loaded GPU tensors."""
        import torch

        dev = torch.device(TORCH_DEVICE)
        X_t = X if isinstance(X, torch.Tensor) else torch.as_tensor(np.asarray(X, dtype=np.float32), device=dev)
        y_t = y if isinstance(y, torch.Tensor) else torch.as_tensor(np.asarray(y, dtype=np.float32), device=dev)
        if not hasattr(self, "net_"):
            self._init_net(X_t.shape[1])
        self._train_one_epoch(X_t, y_t)
        return self

    def fit(self, X, y):
        """Full training for max_iter epochs (used in scan_threshold, b_ensemble.py, app.py)."""
        import torch

        if hasattr(self, "net_"):
            del self.net_
        dev = torch.device(TORCH_DEVICE)
        # Transfer data to GPU once instead of every epoch
        X_t = torch.as_tensor(np.asarray(X, dtype=np.float32), device=dev)
        y_t = torch.as_tensor(np.asarray(y, dtype=np.float32), device=dev)
        self._init_net(X_t.shape[1])
        for _ in range(int(self.max_iter)):
            self._train_one_epoch(X_t, y_t)
        return self

    def predict_proba(self, X):
        import torch

        dev = next(self.net_.parameters()).device
        self.net_.eval()
        X_t = X if isinstance(X, torch.Tensor) else torch.as_tensor(np.asarray(X, dtype=np.float32), device=dev)
        with torch.no_grad():
            p1 = torch.sigmoid(self.net_(X_t).squeeze(-1)).cpu().numpy()
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --------------------------------------------------------------------------- #
# Model registry & compatibility helpers (reused by b_ensemble.py and app.py)
# --------------------------------------------------------------------------- #
def make_models():
    """Fresh default models. LightGBM and TabNet are included only if installed."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "Linear SVM": CalibratedClassifierCV(
            LinearSVC(max_iter=5000, random_state=RANDOM_SEED),
        ),
        "k-NN": KNeighborsClassifier(n_jobs=CPU_JOBS),
        "SVM": SVC(random_state=RANDOM_SEED, probability=True, max_iter=25000),
        "MLP": MLPSklearn(max_iter=200, random_state=RANDOM_SEED),
    }
    for module, name, make in [
        ("catboost", "CatBoost", lambda: __import__("catboost").CatBoostClassifier(
            random_seed=RANDOM_SEED, verbose=False, thread_count=CPU_JOBS,
            allow_writing_files=False)),
        ("lightgbm", "LightGBM", lambda: __import__("lightgbm").LGBMClassifier(
            random_state=RANDOM_SEED, verbosity=-1, n_jobs=CPU_JOBS)),
        ("pytorch_tabnet", "TabNet", lambda: TabNetSklearn()),
    ]:
        if importlib.util.find_spec(module):
            models[name] = make()
        elif name not in _TOLD:
            _TOLD.add(name)
            print(f"[skip] {name} is not installed (module '{module}')")
    return {name: models[name] for name in ORDER if name in models}


def slug(text: str) -> str:
    return text.lower().replace("-", "").replace(" ", "_")


def pick_models(args: list[str]) -> list[str]:
    """Resolve model names or short aliases from CLI args, or return all available."""
    available = list(make_models())
    raw = [a for a in args if not a.startswith("--")]
    if not raw:
        return available

    lookup = {slug(n): n for n in available}
    lookup.update({k: v for k, v in ALIASES.items() if v in available})

    chosen = []
    for a in raw:
        key = slug(a)
        if key not in lookup:
            sys.exit(f"Unknown model '{a}'. Available: {', '.join(sorted(lookup))}")
        chosen.append(lookup[key])
    return chosen


def get_data():
    """Reuse load.py and restrict to reports/features_final.txt.
    Returns (X_train, y_train, X_val, y_val) for b_ensemble.py compatibility;
    this tuning script ONLY uses X_train and y_train."""
    df = load_dataset()
    X_train, X_val, _, y_train, y_val, _ = train_val_test(df, seed=RANDOM_SEED)
    if not Path(FEATURES_FILE).exists():
        sys.exit(f"{FEATURES_FILE} not found. Run b_experiments.py collinearity first.")
    columns = Path(FEATURES_FILE).read_text().split()
    X_tr = X_train[columns]
    X_va = X_val[columns]
    print(f"Loaded {X_tr.shape[1]} features from {FEATURES_FILE} (train rows: {len(X_tr):,})")
    assert X_tr.shape[1] == len(columns), (
        f"Feature count mismatch: got {X_tr.shape[1]}, expected {len(columns)}"
    )
    return X_tr, y_train, X_va, y_val


def with_prefix(pipeline, params: dict) -> dict:
    """Prefix estimator parameter names with '<last_step>__' for sklearn pipelines."""
    step = pipeline.steps[-1][0]
    return {f"{step}__{k}": v for k, v in params.items()}


def param_name(pipeline, name: str) -> str:
    return f"{pipeline.steps[-1][0]}__{name}"


def pipeline_for(name: str, params: dict | None = None):
    """Build the exact preprocessing + model pipeline from b_experiments.py."""
    pipeline = build(make_models()[name])
    if params:
        pipeline.set_params(**with_prefix(pipeline, params))
    return pipeline


def params_from_text(text: str) -> dict:
    """Parse JSON Best_params back to a Python dict (lists -> tuples for sklearn)."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(text).items()}


def _to_native(obj):
    """Convert numpy scalars/tuples so JSON serialization never produces stringified numbers."""
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def save_row(path: Path, row: dict) -> None:
    """Add or replace one model's row in a CSV so interrupted runs can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        key_col = table.columns[0]
        table = pd.concat([old[old[key_col] != row[key_col]], table], ignore_index=True)
    table.to_csv(path, index=False)


# --------------------------------------------------------------------------- #
# Metric & fixed-patience early-stopping helpers
# --------------------------------------------------------------------------- #
def _clip_proba(p: np.ndarray) -> np.ndarray:
    """Clip probabilities to [1e-7, 1 - 1e-7] before log-loss so log(0) never occurs."""
    return np.clip(np.asarray(p, dtype=float), 1e-7, 1.0 - 1e-7)


def _fold_metrics(y_true, score: np.ndarray, is_proba: bool) -> dict:
    """Compute all 6 metrics for one fold at the standard threshold (0.5 or 0.0 for SVM)."""
    y_arr = np.asarray(y_true)
    thresh = 0.5 if is_proba else 0.0
    pred = (score >= thresh).astype(int)
    ll = float(log_loss(y_arr, _clip_proba(score))) if is_proba else float("nan")
    return {
        "PR_AUC": float(average_precision_score(y_arr, score)),
        "LogLoss": ll,
        "F1": float(f1_score(y_arr, pred, zero_division=0)),
        "FPR": float(false_positive_rate(y_arr, pred)),
        "ROC_AUC": float(roc_auc_score(y_arr, score)),
        "MCC": float(matthews_corrcoef(y_arr, pred)),
    }


def _aggregate_folds(fold_list: list[dict]) -> dict:
    """Mean of every metric across folds + fold standard deviation of PR-AUC and F1."""
    df = pd.DataFrame(fold_list)
    out = {col: float(df[col].mean()) for col in df.columns}
    out["PR_AUC_std"] = float(df["PR_AUC"].std(ddof=1)) if len(df) > 1 else 0.0
    out["F1_std"] = float(df["F1"].std(ddof=1)) if len(df) > 1 else 0.0
    return out


class EarlyStopTracker:
    """Fixed-patience early stopper on 3-step moving-average validation log-loss.

    All folds advance together; after `min_steps` warm-up steps, training stops once
    the 3-step moving average fails to improve by at least `tol` for `patience` steps.
    """

    def __init__(self, min_steps: int, patience: int, tol: float = EARLY_STOP_TOL, ma_window: int = 3):
        self.min_steps = min_steps
        self.patience = patience
        self.tol = tol
        self.ma_window = ma_window
        self.raw_losses: list[float] = []
        self.best_ma = float("inf")
        self.best_step = 0
        self.no_improve = 0

    def update(self, step: int, mean_val_logloss: float) -> tuple[float, bool, bool]:
        self.raw_losses.append(float(mean_val_logloss))
        window = self.raw_losses[-self.ma_window:]
        ma = float(np.mean(window))

        is_best = False
        if self.best_step == 0 or (self.best_ma - ma) >= self.tol:
            self.best_ma = ma
            self.best_step = step
            self.no_improve = 0
            is_best = True
        elif step >= self.min_steps:
            self.no_improve += 1

        should_stop = (step >= self.min_steps) and (self.no_improve >= self.patience)
        return ma, is_best, should_stop


class StagnationCallback:
    """Stop an Optuna study after `patience` consecutive non-improving trials past startup."""

    def __init__(self, startup_trials: int = N_STARTUP_TRIALS, patience: int = STAGNATION_PATIENCE):
        self.startup_trials = startup_trials
        self.patience = patience
        self.best_value = -float("inf")
        self.no_improve = 0

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        val = trial.value if trial.state == optuna.trial.TrialState.COMPLETE else None
        if val is not None and val > self.best_value + 1e-12:
            self.best_value = val
            self.no_improve = 0
            return
        # Only start counting stagnation after the initial random startup trials.
        if trial.number + 1 > self.startup_trials:
            self.no_improve += 1
            if self.no_improve >= self.patience:
                print(f"   [stagnation] No improvement for {self.patience} trials after startup -> stopping.")
                study.stop()


# --------------------------------------------------------------------------- #
# Conditional Optuna search spaces (with sklearn >= 1.8 LR & LightGBM GOSS)
# --------------------------------------------------------------------------- #
def _lgbm_supports_goss() -> bool:
    """Test once whether the installed LightGBM supports boosting_type='goss' cleanly."""
    global _GOSS_OK
    if _GOSS_OK is not None:
        return _GOSS_OK
    try:
        from lightgbm import LGBMClassifier
        rng = np.random.default_rng(RANDOM_SEED)
        X_tmp = rng.normal(size=(40, 4))
        y_tmp = np.array([0, 1] * 20)
        LGBMClassifier(boosting_type="goss", n_estimators=2, verbosity=-1).fit(X_tmp, y_tmp)
        _GOSS_OK = True
    except Exception:
        _GOSS_OK = False
    return _GOSS_OK


def suggest_params(name: str, trial: optuna.Trial) -> tuple[dict, dict]:
    """Sample one conditional configuration from Optuna.

    Returns:
        params   : dict ready for pipeline_for(name, params) (exact sklearn/TabNet keys)
        log_meta : extra readable labels (e.g., penalty name, kept in the trial log)
    """
    log_meta = {}

    if name == "Logistic Regression":
        C = trial.suggest_float("C", 1e-4, 1e6, log=True)
        pair = trial.suggest_categorical("solver_penalty", ["lbfgs_l2", "saga_l1", "saga_l2", "saga_elasticnet"])
        solver, penalty = pair.split("_", 1)
        cw_opts = [None] if TUNE_METRIC == "LogLoss" else [None, "balanced"]
        cw = trial.suggest_categorical("class_weight", cw_opts)
        params = {"C": C, "solver": solver, "class_weight": cw, "max_iter": 2000}
        log_meta.update({"solver": solver, "penalty": penalty})

        if penalty == "elasticnet":
            l1_ratio = trial.suggest_float("l1_ratio", 0.1, 0.9)
            params["l1_ratio"] = l1_ratio
            if _SKLEARN_VER < (1, 8):
                params["penalty"] = "elasticnet"
        elif _SKLEARN_VER >= (1, 8):
            # sklearn >= 1.8 uses l1_ratio instead of the deprecated penalty argument.
            params["l1_ratio"] = 1.0 if penalty == "l1" else 0.0
        else:
            params["penalty"] = penalty
        return params, log_meta

    if name == "Linear SVM":
        penalty = trial.suggest_categorical("penalty", ["l1", "l2"])
        # LinearSVC only supports squared_hinge when penalty="l1"
        loss = (
            "squared_hinge"
            if penalty == "l1"
            else trial.suggest_categorical("loss", ["hinge", "squared_hinge"])
        )
        cw_opts = [None] if TUNE_METRIC == "LogLoss" else [None, "balanced"]
        params = {
            "estimator__C": trial.suggest_float("C", 1e-3, 100.0, log=True),
            "estimator__penalty": penalty,
            "estimator__loss": loss,
            "estimator__class_weight": trial.suggest_categorical("class_weight", cw_opts),
            "estimator__dual": "auto",
            "estimator__max_iter": 5000,
            "method": trial.suggest_categorical("calib_method", ["sigmoid", "isotonic"]),
        }
        log_meta.update({"penalty": penalty, "loss": loss, "calib_method": params["method"]})
        return params, log_meta

    if name == "k-NN":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 1, 50),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "metric": trial.suggest_categorical("metric", ["euclidean", "manhattan"]),
        }, log_meta

    if name == "SVM":
        kernel = trial.suggest_categorical("kernel", ["rbf", "poly"])
        cw_opts = [None] if TUNE_METRIC == "LogLoss" else [None, "balanced"]
        params = {
            "kernel": kernel,
            "C": trial.suggest_float("C", 1e-2, 1e4, log=True),
            "class_weight": trial.suggest_categorical("class_weight", cw_opts),
        }
        if kernel in ("rbf", "poly"):
            params["gamma"] = trial.suggest_float("gamma", 1e-4, 1.0, log=True)
        if kernel == "poly":
            params["degree"] = trial.suggest_int("degree", 2, 3)
        return params, log_meta

    if name == "Extra Trees":
        cw_opts = [None] if TUNE_METRIC == "LogLoss" else [None, "balanced", "balanced_subsample"]
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
            "max_depth": trial.suggest_categorical("max_depth", [None, 8, 12, 16, 20, 28, 36]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 15),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0]),
            "bootstrap": trial.suggest_categorical("bootstrap", [False, True]),
            "class_weight": trial.suggest_categorical("class_weight", cw_opts),
        }, log_meta

    if name == "CatBoost":
        return {
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 1e-3, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 5.0),
            "border_count": trial.suggest_categorical("border_count", [64, 128, 254]),
            # "auto_class_weights": trial.suggest_categorical("auto_class_weights", [None, "Balanced"]),
        }, log_meta

    if name == "LightGBM":
        boost_opts = ["gbdt", "goss"] if _lgbm_supports_goss() else ["gbdt"]
        btype = trial.suggest_categorical("boosting_type", boost_opts)
        cw_opts = [None] if TUNE_METRIC == "LogLoss" else [None, "balanced"]
        params = {
            "boosting_type": btype,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 511),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "class_weight": trial.suggest_categorical("class_weight", cw_opts),
            "extra_trees":trial.suggest_categorical("extra_trees", [True, False])
        }
        if btype == "goss":
            # GOSS performs its own gradient-based sampling and cannot be combined with bagging.
            params["subsample"] = 1.0
            params["subsample_freq"] = 0
        else:
            sub = trial.suggest_float("subsample", 0.5, 1.0)
            params["subsample"] = sub
            params["subsample_freq"] = 1 if sub < 1.0 else 0
        return params, log_meta

    if name == "MLP":
        solver = trial.suggest_categorical("solver", ["adam", "sgd"])
        arch_map = {
            "64": (64,), "128": (128,), "256": (256,), "512": (512,), "1024": (1024,),
            "128_64": (128, 64), "256_128": (256, 128), "128_64_32": (128, 64, 32), "512_256": (512, 256)
        }
        arch_key = trial.suggest_categorical("hidden_layer_sizes", list(arch_map))
        params = {
            "solver": solver,
            "hidden_layer_sizes": arch_map[arch_key],
            "activation": trial.suggest_categorical("activation", ["relu", "tanh"]),
            "alpha": trial.suggest_float("alpha", 1e-6, 1e-1, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512]),
            "max_iter": trial.suggest_int("max_iter", 50, 500, step=25),
            "early_stopping": False,  # controlled explicitly by our fixed-patience loop
            "random_state": RANDOM_SEED,
        }
        if solver == "adam":
            params["learning_rate_init"] = trial.suggest_float("lr_adam", 1e-4, 1e-2, log=True)
        else:
            params["learning_rate_init"] = trial.suggest_float("lr_sgd", 1e-3, 1e-1, log=True)
            params["momentum"] = trial.suggest_float("momentum", 0.0, 0.95)
            params["nesterovs_momentum"] = True
        return params, log_meta

    if name == "TabNet":
        opt = trial.suggest_categorical("optimizer", ["Adam", "AdamW", "SGD"])
        params = {
            "optimizer": opt,
            "n_d": trial.suggest_categorical("n_d", [16, 32, 64, 128, 256]),
            "n_steps": trial.suggest_int("n_steps", 2, 6),
            "gamma": trial.suggest_float("gamma", 1.0, 2.0),
            "lambda_sparse": trial.suggest_float("lambda_sparse", 1e-6, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [1024, 2048, 4096]),
            "mask_type": trial.suggest_categorical("mask_type", ["sparsemax", "entmax"]),
            "max_epochs": 150,
            "patience": 20,
        }
        if opt == "Adam":
            params["lr"] = trial.suggest_float("lr_adam", 1e-3, 5e-2, log=True)
        elif opt == "AdamW":
            params["lr"] = trial.suggest_float("lr_adamw", 1e-3, 5e-2, log=True)
            params["weight_decay"] = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        else:
            params["lr"] = trial.suggest_float("lr_sgd", 5e-3, 2e-1, log=True)
            params["momentum"] = trial.suggest_float("momentum", 0.0, 0.95)
        return params, log_meta

    raise ValueError(f"Unknown model: {name}")


def warn_if_at_edge(name: str, params: dict) -> None:
    """Print a warning whenever a winning numeric parameter sits at the edge of its search range."""
    bounds = dict(NUMERIC_BOUNDS.get(name, {}))
    # Add conditional learning-rate bounds for MLP and TabNet.
    if name == "MLP":
        bounds["learning_rate_init"] = (1e-3, 1e-1) if params.get("solver") == "sgd" else (1e-4, 1e-2)
    elif name == "TabNet":
        bounds["lr"] = (5e-3, 2e-1) if params.get("optimizer") == "SGD" else (1e-3, 5e-2)

    for k, (lo, hi) in bounds.items():
        if k not in params or not isinstance(params[k], (int, float, np.number)):
            continue
        val = float(params[k])
        if lo > 0 and hi / lo >= 100:
            pos = (np.log10(max(val, 1e-15)) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
        else:
            pos = (val - lo) / max(hi - lo, 1e-12)
        if pos <= 0.03:
            print(f"   [edge-warn] {name}.{k}={val:g} is at the LOWER edge ({lo:g}) of its search range.")
        elif pos >= 0.97:
            print(f"   [edge-warn] {name}.{k}={val:g} is at the UPPER edge ({hi:g}) of its search range.")


# --------------------------------------------------------------------------- #
# Fold evaluation with fixed-patience early stopping (iterative models)
# --------------------------------------------------------------------------- #
def _prep_folds(name: str, X: pd.DataFrame, y: pd.Series, splits: list):
    """Fit the exact b_experiments.py preprocessor (log1p + StandardScaler) inside each fold."""
    base_pipe = pipeline_for(name)
    pre_template = base_pipe[:-1]  # log1p + StandardScaler only (the data has no missing/sentinel values); zero leakage across folds
    prepared = []
    y_arr = np.asarray(y)
    for tr_idx, va_idx in splits:
        pre = clone(pre_template)
        X_tr = pre.fit_transform(X.iloc[tr_idx], y_arr[tr_idx])
        X_va = pre.transform(X.iloc[va_idx])
        prepared.append((X_tr, y_arr[tr_idx], X_va, y_arr[va_idx], tr_idx, va_idx))
    return prepared


def _eval_no_iter(name: str, params: dict | None, X: pd.DataFrame, y: pd.Series, splits: list):
    """Standard CV evaluation for models without an iteration axis (LR, Linear SVM, k-NN, SVM)."""
    fold_rows = []
    y_arr = np.asarray(y)
    for tr_idx, va_idx in splits:
        pipe = pipeline_for(name, params)
        pipe.fit(X.iloc[tr_idx], y_arr[tr_idx])
        if hasattr(pipe, "predict_proba"):
            score = pipe.predict_proba(X.iloc[va_idx])[:, 1]
            is_proba = True
        else:
            score = pipe.decision_function(X.iloc[va_idx])
            is_proba = False
        fold_rows.append(_fold_metrics(y_arr[va_idx], score, is_proba))
    return _aggregate_folds(fold_rows), None, {}


def _eval_lightgbm(params: dict | None, X: pd.DataFrame, y: pd.Series, splits: list, trial=None):
    """Fixed-patience LightGBM CV using lgb.cv with explicit folds and return_cvbooster=True.

    Note: log1p + StandardScaler is monotonic (all values are >= 0), so tree splits
    on raw X match the pipeline identically. Evaluates every 10 rounds, 3-step moving-average
    log-loss, warm-up=100, patience=50, max=2000 rounds. Reports -smoothed_logloss to Optuna.
    """
    import lightgbm as lgb

    p = dict(params or {})
    lgb_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": p.get("boosting_type", "gbdt"),
        "learning_rate": p.get("learning_rate", 0.1),
        "num_leaves": int(p.get("num_leaves", 31)),
        "min_child_samples": int(p.get("min_child_samples", 20)),
        "colsample_bytree": float(p.get("colsample_bytree", 1.0)),
        "reg_alpha": float(p.get("reg_alpha", 0.0)),
        "reg_lambda": float(p.get("reg_lambda", 0.0)),
        "is_unbalance": (p.get("class_weight") == "balanced"),
        "extra_trees": bool(p.get("extra_trees", False)),
        "seed": RANDOM_SEED,
        "verbosity": -1,
        "n_jobs": CPU_JOBS,
    }
    if lgb_params["boosting_type"] != "goss":
        lgb_params["subsample"] = float(p.get("subsample", 1.0))
        lgb_params["subsample_freq"] = int(p.get("subsample_freq", 0))

    # Every 10 rounds = 1 step -> warm-up 100 rounds (10 steps), patience 50 rounds (5 steps).
    tracker = EarlyStopTracker(min_steps=10, patience=5, tol=EARLY_STOP_TOL, ma_window=3)

    def _fixed_patience_cb(env):
        round_num = env.iteration + 1
        if round_num % 10 != 0:
            return
        step = round_num // 10
        val_ll = float(env.evaluation_result_list[0][2])
        ma_ll, _, should_stop = tracker.update(step, val_ll)
        if trial is not None:
            # The study maximizes -LogLoss (TUNE_METRIC), so report negative log-loss (higher = better).
            trial.report(-ma_ll, step=round_num)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if should_stop:
            raise lgb.EarlyStopException(tracker.best_step * 10, env.evaluation_result_list)

    _fixed_patience_cb.order = 30
    dtrain = lgb.Dataset(X, label=np.asarray(y))
    cv_res = lgb.cv(
        lgb_params,
        dtrain,
        num_boost_round=2000,
        folds=splits,
        stratified=False,
        callbacks=[_fixed_patience_cb],
        return_cvbooster=True,
    )
    best_round = max(10, tracker.best_step * 10)
    boosters = cv_res["cvbooster"].boosters

    fold_rows = []
    y_arr = np.asarray(y)
    for booster, (_, va_idx) in zip(boosters, splits):
        proba = booster.predict(X.iloc[va_idx], num_iteration=best_round)
        fold_rows.append(_fold_metrics(y_arr[va_idx], proba, is_proba=True))

    return _aggregate_folds(fold_rows), best_round, {"n_estimators": best_round}


def _eval_catboost(params: dict | None, prepared_folds: list, trial=None):
    """CatBoost CV; candidates use validation early stopping and retain median best iteration.

    The untuned reference uses CatBoost's library-default iteration count (1,000).
    Optuna candidates may train up to 2,000 iterations with an 80-iteration patience.
    """
    p = dict(params or {})
    search_mode = params is not None and "iterations" not in p
    iterations = int(p.pop("iterations", 2000 if search_mode else 1000))
    base = {
        "iterations": iterations,
        "loss_function": "Logloss",
        "eval_metric": "Logloss",
        "random_seed": RANDOM_SEED,
        "verbose": False,
        "thread_count": CPU_JOBS,
        "allow_writing_files": False,
    }
    base.update(p)

    fold_rows = []
    best_iterations = []
    for X_tr, y_tr, X_va, y_va, _, _ in prepared_folds:
        clf = __import__("catboost").CatBoostClassifier(**base)
        if search_mode:
            clf.fit(
                X_tr, y_tr, eval_set=(X_va, y_va),
                early_stopping_rounds=80, use_best_model=True, verbose=False,
            )
            best_iter = int(getattr(clf, "best_iteration_", -1)) + 1
            best_iter = max(1, best_iter)
        else:
            clf.fit(X_tr, y_tr, verbose=False)
            best_iter = int(getattr(clf, "tree_count_", iterations))

        proba = clf.predict_proba(X_va)[:, 1]
        fold_rows.append(_fold_metrics(y_va, proba, is_proba=True))
        best_iterations.append(best_iter)

    metrics = _aggregate_folds(fold_rows)
    median_iterations = max(1, int(np.median(best_iterations)))
    if trial is not None:
        trial.report(-metrics["LogLoss"], step=median_iterations)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return metrics, median_iterations, {"iterations": median_iterations}


def _eval_mlp(params: dict | None, prepared_folds: list, trial=None):
    """Fixed-patience GPU MLP CV using partial_fit (1 epoch/step across all folds)."""
    import torch

    p = dict(params or {})
    solver = p.get("solver", "adam")
    p["early_stopping"] = False
    p.setdefault("random_state", RANDOM_SEED)
    default_max_ep = 300 if solver == "sgd" else 200
    max_ep = int(p.pop("max_iter", default_max_ep))

    min_ep = min(30 if solver == "sgd" else 20, max_ep)
    patience = 30 if solver == "sgd" else 20
    dev = torch.device(TORCH_DEVICE)

    # Pre-load each fold onto GPU once for the entire trial
    gpu_folds = [
        (
            torch.as_tensor(np.asarray(X_tr, dtype=np.float32), device=dev),
            torch.as_tensor(np.asarray(y_tr, dtype=np.float32), device=dev),
            torch.as_tensor(np.asarray(X_va, dtype=np.float32), device=dev),
            y_va,
        )
        for X_tr, y_tr, X_va, y_va, _, _ in prepared_folds
    ]

    models = [MLPSklearn(max_iter=1, **p) for _ in gpu_folds]
    tracker = EarlyStopTracker(min_steps=min_ep, patience=patience, tol=EARLY_STOP_TOL, ma_window=3)
    best_probas = None

    for epoch in range(1, max_ep + 1):
        step_probas = []
        step_losses = []
        for clf, (X_tr_t, y_tr_t, X_va_t, y_va) in zip(models, gpu_folds):
            clf.partial_fit(X_tr_t, y_tr_t)
            proba = clf.predict_proba(X_va_t)[:, 1]
            step_probas.append(proba)
            step_losses.append(log_loss(y_va, _clip_proba(proba)))

        ma_ll, is_best, should_stop = tracker.update(epoch, float(np.mean(step_losses)))
        if is_best:
            best_probas = step_probas
        if trial is not None:
            trial.report(-ma_ll, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if should_stop:
            break

    best_epoch = max(1, tracker.best_step)
    fold_rows = [
        _fold_metrics(y_va, proba, is_proba=True)
        for proba, (_, _, _, y_va) in zip(best_probas, gpu_folds)
    ]
    return _aggregate_folds(fold_rows), best_epoch, {"max_iter": best_epoch, "early_stopping": False}


def _eval_tabnet(params: dict | None, prepared_folds: list):
    """TabNet CV using its built-in per-fold early stopping (patience=20, max_epochs=150).

    Deviation note: pytorch-tabnet does not expose a 1-epoch partial_fit hook, so each
    fold trains with its own validation split as eval_set and we take the median best epoch.
    """
    p = dict(params or {})
    p.setdefault("max_epochs", 150)
    p.setdefault("patience", 20)
    fold_rows = []
    best_epochs = []

    for X_tr, y_tr, X_va, y_va, _, _ in prepared_folds:
        clf = TabNetSklearn(**p)
        clf.fit(X_tr, y_tr, eval_set=(X_va, y_va))
        proba = clf.predict_proba(X_va)[:, 1]
        fold_rows.append(_fold_metrics(y_va, proba, is_proba=True))
        best_epochs.append(clf.best_epoch_)

    med_epoch = int(np.median(best_epochs))
    return _aggregate_folds(fold_rows), med_epoch, {"max_epochs": med_epoch, "patience": 20}


def _eval_lightgbm_fixed(params, X, y, splits):
    """Confirmation: fixed n_estimators (default 100), no early stopping on the scoring fold."""
    from lightgbm import LGBMClassifier
    p = dict(params or {})
    n_est = int(p.pop("n_estimators", 100))
    y_arr = np.asarray(y)
    rows = []
    for tr_idx, va_idx in splits:
        clf = LGBMClassifier(random_state=RANDOM_SEED, verbosity=-1, n_jobs=CPU_JOBS,
                             n_estimators=n_est, **p)
        clf.fit(X.iloc[tr_idx], y_arr[tr_idx])
        rows.append(_fold_metrics(y_arr[va_idx], clf.predict_proba(X.iloc[va_idx])[:, 1], True))
    return _aggregate_folds(rows), n_est, {}


def _eval_mlp_fixed(params, prepared_folds):
    """Confirmation: train exactly max_iter epochs (default 200 adam / 300 sgd), no fold-based stopping."""
    p = dict(params or {})
    p["early_stopping"] = False
    p.setdefault("random_state", RANDOM_SEED)
    epochs = int(p.pop("max_iter", 300 if p.get("solver") == "sgd" else 200))
    rows = []
    for X_tr, y_tr, X_va, y_va, _, _ in prepared_folds:
        clf = MLPSklearn(max_iter=epochs, **p).fit(X_tr, y_tr)
        rows.append(_fold_metrics(y_va, clf.predict_proba(X_va)[:, 1], True))
    return _aggregate_folds(rows), epochs, {}


def _eval_tabnet_fixed(params, prepared_folds):
    """Confirmation: no eval_set, so TabNetSklearn holds out 10% of the TRAINING part for early stopping."""
    p = dict(params or {})
    p.setdefault("max_epochs", 150)
    p.setdefault("patience", 20)
    rows = []
    for X_tr, y_tr, X_va, y_va, _, _ in prepared_folds:
        clf = TabNetSklearn(**p)
        clf.fit(X_tr, y_tr)
        rows.append(_fold_metrics(y_va, clf.predict_proba(X_va)[:, 1], True))
    return _aggregate_folds(rows), p["max_epochs"], {}

def evaluate_config(name: str, params: dict | None, X: pd.DataFrame, y: pd.Series,
                    splits: list, prepared_folds: list | None = None, trial=None, fixed = False):
    """Dispatch to the right CV evaluator (fixed-patience loop or standard CV)."""
    if fixed:
        if name == "LightGBM":
            return _eval_lightgbm_fixed(params, X, y, splits)
        if name == "MLP":
            return _eval_mlp_fixed(params, prepared_folds)
        if name == "TabNet":
            return _eval_tabnet_fixed(params, prepared_folds)
    
    if name == "LightGBM":
        return _eval_lightgbm(params, X, y, splits, trial=trial)
    if name == "CatBoost":
        folds = prepared_folds if prepared_folds is not None else _prep_folds(name, X, y, splits)
        return _eval_catboost(params, folds, trial=trial)
    if name == "MLP":
        folds = prepared_folds if prepared_folds is not None else _prep_folds(name, X, y, splits)
        return _eval_mlp(params, folds, trial=trial)
    if name == "TabNet":
        folds = prepared_folds if prepared_folds is not None else _prep_folds(name, X, y, splits)
        return _eval_tabnet(params, folds)
    return _eval_no_iter(name, params, X, y, splits)


# --------------------------------------------------------------------------- #
# Outer Optuna search + 5-fold confirmation + threshold scan
# --------------------------------------------------------------------------- #
def make_search_subsample(name: str, X: pd.DataFrame, y: pd.Series, quick: bool):
    """Draw ONE fixed-seed stratified subsample per model for the outer Optuna search."""
    # Reuse the former RF budget/row cap as a starting point if config.yaml has not
    # yet been extended with explicit CatBoost entries.
    rows = ROWS_SEARCH.get(name, ROWS_SEARCH.get("Random Forest"))
    if quick:
        rows = (len(X) // 2) if rows is None else max(2000, rows // 2)
    if rows is not None and rows < len(X):
        X_sub, _, y_sub, _ = train_test_split(X, y, train_size=rows, stratify=y, random_state=RANDOM_SEED)
        return X_sub.reset_index(drop=True), y_sub.reset_index(drop=True)
    return X.reset_index(drop=True), y.reset_index(drop=True)


def run_optuna_search(name: str, X_train: pd.DataFrame, y_train: pd.Series, quick: bool):
    """Run the 3-fold subsampled Optuna search with MedianPruner and stagnation stop."""
    X_sub, y_sub = make_search_subsample(name, X_train, y_train, quick)
    cv3 = StratifiedKFold(n_splits=SEARCH_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    splits = list(cv3.split(X_sub, y_sub))

    # Pre-fit log1p + StandardScaler once per fold for iterative models (identical across trials).
    prepared = _prep_folds(name, X_sub, y_sub, splits) if name in {"CatBoost", "MLP", "TabNet"} else None

    n_trials = TRIAL_BUDGET.get(name, TRIAL_BUDGET.get("Random Forest", 30))
    timeout = TIMEOUT_SEC.get(name, TIMEOUT_SEC.get("Random Forest", 3600))
    if quick:
        n_trials = 8 if name in {"SVM", "TabNet"} else min(12, n_trials)
        timeout = 480  # 8 minutes per model in --quick mode

    print(f"   search: rows={len(X_sub):,} | 3-fold CV | max_trials={n_trials} | timeout={timeout}s")
    sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED, n_startup_trials=N_STARTUP_TRIALS)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=N_STARTUP_TRIALS, n_warmup_steps=0)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    if name in DEFAULT_TRIALS:
        study.enqueue_trial(DEFAULT_TRIALS[name])

    trial_records = []

    def objective(trial: optuna.Trial) -> float:
        t0 = time.time()
        params, log_meta = suggest_params(name, trial)
        try:
            metrics, stopped_step, extra = evaluate_config(
                name, params, X_sub, y_sub, splits, prepared_folds=prepared, trial=trial
            )
            final_params = {**params, **extra}
            trial.set_user_attr("final_params", _to_native(final_params))
            rec = {
                "trial": trial.number,
                "pruned": False,
                "stopped_step": stopped_step,
                "time_sec": round(time.time() - t0, 2),
                **metrics,
                **{f"param_{k}": v for k, v in _to_native(final_params).items()},
                **{f"opt_{k}": v for k, v in log_meta.items()},
            }
            trial_records.append(rec)
            return -metrics["LogLoss"] if TUNE_METRIC == "LogLoss" else metrics["PR_AUC"]
        except optuna.TrialPruned:
            trial_records.append({
                "trial": trial.number,
                "pruned": True,
                "stopped_step": None,
                "time_sec": round(time.time() - t0, 2),
                "PR_AUC": float("nan"),
                "LogLoss": float("nan"),
                **{f"param_{k}": v for k, v in _to_native(params).items()},
                **{f"opt_{k}": v for k, v in log_meta.items()},
            })
            raise

    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        callbacks=[StagnationCallback(N_STARTUP_TRIALS, STAGNATION_PATIENCE)],
        catch=(Exception,),   # a failed trial is logged by Optuna and skipped; the search carries on
    )

    trials_df = pd.DataFrame(trial_records)

    # Collect top 3 distinct completed configurations by the tuning objective (TUNE_METRIC, currently negative LogLoss) for 5-fold confirmation
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    completed.sort(key=lambda t: t.value, reverse=True)
    top3 = []
    seen = set()
    for t in completed:
        p = t.user_attrs.get("final_params", {})
        key = json.dumps(p, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            top3.append(params_from_text(json.dumps(p)))
        if len(top3) == 3:
            break

    return top3, trials_df, len(X_sub)


def _objective_score(metrics: dict) -> float:
    """Higher is better for both PR-AUC and negative Log-Loss."""
    return -metrics["LogLoss"] if TUNE_METRIC == "LogLoss" else metrics["PR_AUC"]


def confirm_on_full_train(name: str, top3: list[dict], X_train: pd.DataFrame, y_train: pd.Series):
    """Re-evaluate library default + top 3 candidates on 100% of X_train with 5-fold CV."""
    splits = list(make_cv().split(X_train, y_train))
    prepared = _prep_folds(name, X_train, y_train, splits) if name in {"CatBoost", "MLP", "TabNet"} else None

    print("   confirming library default on full X_train (5-fold CV) ...")
    t0 = time.time()
    default_metrics, def_step, _ = evaluate_config(name, None, X_train, y_train, splits,prepared_folds=prepared, fixed=True)
    default_sec = time.time() - t0
    print(f"     default | LogLoss={default_metrics['LogLoss']:.4f} | PR-AUC={default_metrics['PR_AUC']:.4f} "
          f"| F1={default_metrics['F1']:.4f} | step={def_step}")

    best_params, best_metrics, best_sec = {}, default_metrics, default_sec
    for idx, cand in enumerate(top3, start=1):
        t0 = time.time()
        m, step, extra = evaluate_config(name, cand, X_train, y_train, splits,prepared_folds=prepared, fixed=True)
        sec = time.time() - t0
        merged = {**cand, **extra}
        print(f"     cand {idx}/{len(top3)} | LogLoss={m['LogLoss']:.4f} | PR-AUC={m['PR_AUC']:.4f} "
              f"(±{m['PR_AUC_std']:.4f}) | F1={m['F1']:.4f} | FPR={m['FPR']:.4f} | step={step}")
        if _objective_score(m) > _objective_score(best_metrics):
            best_params, best_metrics, best_sec = merged, m, sec

    if not best_params:
        print(f"     [guard] No candidate beat library default on 5-fold {TUNE_METRIC} -> keeping default.")

    return default_metrics, default_sec, best_params, best_metrics, best_sec


def scan_threshold(pipeline, X: pd.DataFrame, y: pd.Series):
    """Tune decision threshold on 5-fold OOF probabilities and return (best_thresh, cm_dict)."""
    y_arr = np.asarray(y)
    if not hasattr(pipeline, "predict_proba"):
        print("   no probabilities (SVM): threshold stays at default (0.0 on decision_function)")
        scores = cross_val_predict(pipeline, X, y_arr, cv=make_cv(), method="decision_function")
        preds = (scores >= 0.0).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_arr, preds, labels=[0, 1]).ravel()
        return None, {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}

    proba = cross_val_predict(pipeline, X, y_arr, cv=make_cv(), method="predict_proba")[:, 1]
    table = pd.DataFrame([{"threshold": t, **all_metrics(y_arr, proba, t)} for t in THRESHOLDS]).set_index("threshold")
    best = float(table["F1"].idxmax())
    preds = (proba >= best).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_arr, preds, labels=[0, 1]).ravel()
    print(f"   best OOF F1={table.loc[best, 'F1']:.4f} at threshold={best:g} (default 0.5)")
    print(f"   OOF Confusion Matrix @ {best:g} -> TN={tn:,} | FP={fp:,} | FN={fn:,} | TP={tp:,}")
    return best, {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


# --------------------------------------------------------------------------- #
# Tune one model end-to-end
# --------------------------------------------------------------------------- #
def tune_one(name: str, X_train: pd.DataFrame, y_train: pd.Series, quick: bool) -> None:

    print(f"\n{'=' * 72}\n{name}  (Optuna TPE + MedianPruner | {'QUICK' if quick else 'FULL'})\n{'=' * 72}")
    top3, trials_df, rows_used = run_optuna_search(name, X_train, y_train, quick)

    if not top3:
        print(f"   [warn] {name} produced no completed trials -- skipping confirmation.")
        return

    default_m, default_sec, best_params, tuned_m, tuned_sec = confirm_on_full_train(
        name, top3, X_train, y_train
    )
    warn_if_at_edge(name, best_params)

    print("   threshold scan (5-fold OOF on full X_train) ...")
    threshold, cm = scan_threshold(pipeline_for(name, best_params), X_train, y_train)

    # Save in the existing tuning_results.csv schema (without Val_* since X_val is never used).
    row = {
        "Model": name,
        "Method": "optuna_v2",
        "Trials": len(trials_df),
        "Rows_searched": rows_used,
        "Best_params": json.dumps(_to_native(best_params)),
        "Threshold": threshold,
        "Default_F1": default_m["F1"],
        "Default_FPR": default_m["FPR"],
        "Default_MCC": default_m["MCC"],
        "Default_ROC_AUC": default_m["ROC_AUC"],
        "Default_PR_AUC": default_m["PR_AUC"],
        "Default_F1_std": default_m["F1_std"],
        "Default_PR_AUC_std": default_m["PR_AUC_std"],
        "Default_LogLoss": default_m["LogLoss"],
        "Default_Time_Sec": round(default_sec / CONFIRM_FOLDS, 2),
        "Tuned_F1": tuned_m["F1"],
        "Tuned_FPR": tuned_m["FPR"],
        "Tuned_MCC": tuned_m["MCC"],
        "Tuned_ROC_AUC": tuned_m["ROC_AUC"],
        "Tuned_PR_AUC": tuned_m["PR_AUC"],
        "Tuned_PR_AUC_std": tuned_m["PR_AUC_std"],
        "Tuned_LogLoss": tuned_m["LogLoss"],
        "Tuned_F1_std": tuned_m["F1_std"],
        "Tuned_Time_Sec": round(tuned_sec / CONFIRM_FOLDS, 2),
        "OOF_TN": cm["TN"],
        "OOF_FP": cm["FP"],
        "OOF_FN": cm["FN"],
        "OOF_TP": cm["TP"],
    }
    save_row(RESULTS_FILE, row)

    print(f"   saved winner -> {RESULTS_FILE}")


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #
GPU_MODELS = {"MLP", "TabNet"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Optuna tuning (train split only).")
    p.add_argument("--quick", action="store_true", help="smaller budget; results in <tuning_dir>_quick")
    p.add_argument("--worker", default=None, help=argparse.SUPPRESS)   # internal: model name for a child process
    return p.parse_args(argv)


def apply_paths(args):
    global OUT_DIR, RESULTS_FILE
    OUT_DIR = stage_dir("tuning_dir", args.quick)
    RESULTS_FILE = OUT_DIR / "tuning_results.csv"


def _common_flags(args: argparse.Namespace) -> list[str]:
    if args.quick:
        return ["--quick"]
    else: return []


def _merge_parts() -> None:
    """Fold the per-model part files written by workers into tuning_results.csv."""
    parts = sorted((OUT_DIR / "parts").glob("*.csv"))
    for part in parts:
        save_row(RESULTS_FILE, pd.read_csv(part).iloc[0].to_dict())
        part.unlink()
    try:
        (OUT_DIR / "parts").rmdir()
    except OSError:
        pass


def run_parallel(names: list[str], args: argparse.Namespace) -> None:
    """Tune several models at once, each in its own process, then merge their result rows."""
    log_dir = OUT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "parts").mkdir(parents=True, exist_ok=True)
    cpu_models = [n for n in names if not (TORCH_DEVICE == "cuda" and n in GPU_MODELS)]
    gpu_models = [n for n in names if n not in cpu_models]
    workers = max(1, min(get_jobs(), len(cpu_models) or 1))
    inner = max(1, (os.cpu_count() or 2) // workers)

    def launch(name: str, inner_jobs: int) -> tuple[str, int]:
        env = {**os.environ, "PHISH_INNER_JOBS": str(inner_jobs)}
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", name, *_common_flags(args)]
        t0 = time.time()
        with open(log_dir / f"tuning_{slug(name)}.log", "w", encoding="utf-8") as fh:
            code = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        print(f"  [{'ok' if code == 0 else 'FAIL'}] {name} finished in {time.time() - t0:.0f}s "
              f"(log: {log_dir / f'tuning_{slug(name)}.log'})")
        return name, code

    print(f"Parallel tuning: {len(cpu_models)} CPU model(s) on {workers} worker(s) "
          f"({inner} inner thread(s) each)" + (f"; then {gpu_models} one at a time" if gpu_models else ""))
    if cpu_models:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda n: launch(n, inner), cpu_models))
    for name in gpu_models:                 # GPU models never share the device
        launch(name, max(1, (os.cpu_count() or 2) - 2))
    _merge_parts()


def plot_confusion_matrices(res: pd.DataFrame, out_path: Path) -> None:
    """Plot a grid of 5-fold OOF confusion matrices from tuning_results.csv."""
    req = {"OOF_TN", "OOF_FP", "OOF_FN", "OOF_TP"}
    if not req.issubset(res.columns) or res.dropna(subset=list(req)).empty:
        print("[skip] no OOF confusion-matrix data in tuning_results.csv (rows predate this feature; "
              "delete the file or back-fill the OOF_* columns).")
        return
    valid = res.dropna(subset=list(req)).reset_index(drop=True)
    if valid.empty:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(valid)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (_, row) in zip(axes, valid.iterrows()):
        cm = np.array([
            [int(row["OOF_TN"]), int(row["OOF_FP"])],
            [int(row["OOF_FN"]), int(row["OOF_TP"])],
        ])
        cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
        ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)

        for i in range(2):
            for j in range(2):
                color = "white" if cm_pct[i, j] > 50 else "black"
                ax.text(j, i, f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)",
                        ha="center", va="center", color=color, fontsize=10, fontweight="bold")

        th = f"{row['Threshold']:g}" if pd.notna(row.get("Threshold")) else "0.0"
        tn, fp, fn, tp = cm.ravel()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        ax.set_title(f"{row['Model']}\n(thr={th}, OOF F1={f1:.4f})", fontsize=10)
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["Actual 0", "Actual 1"])

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle("5-Fold OOF Confusion Matrices (Tuned Models on X_train)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved confusion matrix grid -> {out_path}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    apply_paths(args)
    names = pick_models([args.worker] if args.worker else (RUN.get("models") or []))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.worker:                          # child process: write a part file, no merge, no own log
        global RESULTS_FILE
        final_file = RESULTS_FILE
        done = set(pd.read_csv(final_file)["Model"]) if final_file.exists() else set()
        RESULTS_FILE = OUT_DIR / "parts" / f"{slug(names[0])}.csv"
        X_train, y_train, _, _ = get_data()
        for name in names:
            if name in done:
                print(f"[skip] {name} already has a row in {final_file}")
                continue
            tune_one(name, X_train, y_train, quick=args.quick)
        return

    with run_log(OUT_DIR / "logs", "tuning_run"):
        print(f"Features: {FEATURES_FILE} | objective: {TUNE_METRIC} | outputs: {OUT_DIR} | jobs: {get_jobs()} | quick: {args.quick}")
        X_train, y_train, _, _ = get_data()

        done = set(pd.read_csv(RESULTS_FILE)["Model"]) if RESULTS_FILE.exists() else set()
        todo = [n for n in names if n not in done]
        for n in names:
            if n not in todo:
                print(f"[skip] {n} already has a row in {RESULTS_FILE} (delete tuning_results.csv to redo)")

        if get_jobs() > 1 and len(todo) > 1:
            run_parallel(todo, args)
        else:
            for name in todo:
                try:
                    tune_one(name, X_train, y_train, quick=args.quick)
                except Exception as exc:
                    print(f"\n[error] {name} failed: {type(exc).__name__}: {exc}")

        if RESULTS_FILE.exists():
            res = pd.read_csv(RESULTS_FILE)
            cols = [
                "Model", "Trials", "Default_LogLoss", "Tuned_LogLoss",
                "Default_PR_AUC", "Tuned_PR_AUC", "Default_F1", "Tuned_F1",
            ]
            res["dLogLoss"] = (res["Tuned_LogLoss"] - res["Default_LogLoss"]).round(4)
            res["dPR_AUC"] = (res["Tuned_PR_AUC"] - res["Default_PR_AUC"]).round(4)
            print("\nTUNED vs DEFAULT (5-fold CV on X_train; default = library settings inside the same pipeline)")
            print(res[cols + ["dLogLoss", "dPR_AUC"]].round(4).to_string(index=False))
            plot_confusion_matrices(res, OUT_DIR / "confusion_matrices.png")
        print(f"\nDone. Outputs in {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()