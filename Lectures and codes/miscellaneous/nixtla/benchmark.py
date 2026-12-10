"""
benchmark.py
Several models from all three Nixtla libraries, back-tested together with cross_validation.

    StatsForecast(...).cross_validation(df, h, n_windows, step_size)    one call for all stats models
    MLForecast(...).cross_validation(df, n_windows, h, step_size)       one call for all ML models
    NeuralForecast(...).cross_validation(df, n_windows, step_size)      one call for all networks

Each call returns one row per (cutoff, date) with the actual y and one column per model. The three
tables are merged on (unique_id, ds, cutoff, y), scored per window with utilsforecast.evaluate
(MAE, RMSE, sMAPE, MASE), averaged over the windows and ranked in a leaderboard.

No Streamlit in here: the app calls run_backtest, evaluate_backtest and leaderboard.
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import asdict, dataclass, field, fields
from functools import partial
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import logging
for _name in ("lightning", "lightning.pytorch", "pytorch_lightning", "lightning_fabric"):
    logging.getLogger(_name).setLevel(logging.ERROR)  # no "GPU available" chatter per model

# --------------------------------------------------------------------------------------
# Which models each library offers (display name -> available on this machine?)
# --------------------------------------------------------------------------------------
STATS_MODELS = ["AutoARIMA", "AutoETS", "AutoTheta", "SeasonalNaive", "Naive", "HistoricAverage"]
NEURAL_MODELS = ["NHITS", "MLP", "LSTM", "RNN"]

ML_MODELS: List[str] = ["RandomForest", "LinearRegression"]
try:  # on a Mac without libomp, LightGBM/XGBoost raise OSError/XGBoostError, not ImportError
    from lightgbm import LGBMRegressor
    ML_MODELS.insert(0, "LightGBM")
except Exception:
    LGBMRegressor = None
try:
    from xgboost import XGBRegressor
    ML_MODELS.insert(1 if LGBMRegressor else 0, "XGBoost")
except Exception:
    XGBRegressor = None

METRICS = ["MAE", "RMSE", "sMAPE", "MASE"]
METRIC_HELP = {
    "MAE": "Mean absolute error, in the units of the data.",
    "RMSE": "Root mean squared error: punishes large misses more than MAE.",
    "sMAPE": "Symmetric MAPE, |y-ŷ| / (|y|+|ŷ|), in % (0-100%). Scale-free; fine with zeros.",
    "MASE": "MAE divided by the in-sample MAE of a seasonal naive forecast (on the training data). Below 1: smaller "
            "errors than that benchmark had in-sample. Even SeasonalNaive itself can score above 1 on new data.",
}

DEFAULT_MODELS = {
    "stats_models": ["AutoARIMA", "AutoETS", "SeasonalNaive"],
    "ml_models": ["LightGBM"] if "LightGBM" in ML_MODELS else ["RandomForest"],
    "neural_models": ["NHITS"],
}


# --------------------------------------------------------------------------------------
# The configuration: everything needed to repeat a run. Saved and loaded as JSON.
# --------------------------------------------------------------------------------------
CONFIG_VERSION = 1


@dataclass
class BacktestConfig:
    # data
    data_source: str = "Sample Dataset"          # or "Upload CSV"
    dataset_name: Optional[str] = None           # sample dataset
    csv_name: Optional[str] = None               # name of the uploaded file (the file is not stored)
    date_col: Optional[str] = None
    value_col: Optional[str] = None
    # series
    freq: str = "MS"
    season_length: int = 12
    transform: str = "none"                      # see TRANSFORMS; models see transformed values
    # back-test
    horizon: int = 12
    n_windows: int = 3
    step_size: int = 12
    # models
    stats_models: List[str] = field(default_factory=lambda: list(DEFAULT_MODELS["stats_models"]))
    ml_models: List[str] = field(default_factory=lambda: list(DEFAULT_MODELS["ml_models"]))
    neural_models: List[str] = field(default_factory=lambda: list(DEFAULT_MODELS["neural_models"]))
    # model settings
    ml_lags: List[int] = field(default_factory=lambda: [1, 12])
    ml_difference: bool = True
    nn_input_size: int = 24
    nn_max_steps: int = 200
    # leaderboard
    rank_metric: str = "MASE"
    top_k: int = 3

    @property
    def all_models(self) -> List[str]:
        return [*self.stats_models, *self.ml_models, *self.neural_models]

    def to_json(self) -> str:
        return json.dumps({"app": "nixtla-streamlit-backtest", "version": CONFIG_VERSION,
                           "config": asdict(self)}, indent=2)

    @classmethod
    def from_json(cls, text: str) -> Tuple["BacktestConfig", List[str]]:
        """Parse a saved configuration. Raises ValueError with a readable message if it is unusable;
        returns warnings for anything it had to drop or correct."""
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"The file is not valid JSON (line {e.lineno}, column {e.colno}: {e.msg}).")
        if not isinstance(raw, dict):
            raise ValueError("The JSON does not hold a configuration object.")
        body = raw.get("config", raw)  # accept the bare dict too
        if not isinstance(body, dict):
            raise ValueError("The 'config' entry must be an object.")

        notes: List[str] = []
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(body) - known)
        if unknown:
            notes.append(f"Ignored unknown settings: {', '.join(unknown)}.")
        cfg = cls()
        for f in fields(cls):
            if f.name not in body:
                continue
            value, default = body[f.name], getattr(cfg, f.name)
            try:
                if isinstance(default, bool):
                    if not isinstance(value, bool):
                        raise TypeError
                elif isinstance(default, int):
                    value = int(value)
                    if value < 1:
                        raise ValueError
                elif isinstance(default, list):
                    if not isinstance(value, list):
                        raise TypeError
                    if f.name == "ml_lags":
                        value = sorted({int(v) for v in value if int(v) >= 1})
                    else:
                        value = [str(v) for v in value]
                elif value is not None:
                    value = str(value)
            except (TypeError, ValueError):
                notes.append(f"'{f.name}' had an invalid value ({value!r}); the default was kept.")
                continue
            setattr(cfg, f.name, value)

        for name, allowed in [("stats_models", STATS_MODELS), ("ml_models", ML_MODELS),
                              ("neural_models", NEURAL_MODELS)]:
            chosen = getattr(cfg, name)
            dropped = [m for m in chosen if m not in allowed]
            if dropped:
                notes.append(f"Not available here, dropped: {', '.join(dropped)}.")
                setattr(cfg, name, [m for m in chosen if m in allowed])
        if cfg.rank_metric not in METRICS:
            notes.append(f"Unknown ranking metric '{cfg.rank_metric}'; using MASE.")
            cfg.rank_metric = "MASE"
        if cfg.data_source not in ("Sample Dataset", "Upload CSV"):
            notes.append(f"Unknown data source '{cfg.data_source}'; using the sample datasets.")
            cfg.data_source = "Sample Dataset"
        if cfg.transform not in TRANSFORMS:
            notes.append(f"Unknown transform '{cfg.transform}'; no transform is used.")
            cfg.transform = "none"
        if not cfg.ml_lags:
            cfg.ml_lags = [1]
        return cfg, notes


# --------------------------------------------------------------------------------------
# Transforming the target
# --------------------------------------------------------------------------------------
# The models are trained on transformed values (to tame growth that widens over time, or a skewed series),
# and every forecast is transformed back before it is scored or plotted, so metrics stay in the data's units.
TRANSFORMS = {"none": "None", "sqrt": "Square root", "log": "Log", "log1p": "Log of (1 + value)"}
TRANSFORM_HELP = {
    "none": "The models see the values as they are.",
    "sqrt": "Square root: softens growth that gets bigger over time; needs values of 0 or more.",
    "log": "Log: turns growth by a constant percentage into a straight line and seasonal swings that grow with "
           "the level into even ones; needs values above 0.",
    "log1p": "Log of (1 + value): like Log, but works with zeros (e.g. counts); needs values above -1.",
}


def apply_transform(y, transform: str):
    if transform == "sqrt":
        return np.sqrt(y)
    if transform == "log":
        return np.log(y)
    if transform == "log1p":
        return np.log1p(y)
    return y


def invert_transform(z, transform: str):
    if transform == "sqrt":
        return np.square(np.clip(z, 0, None))  # a negative forecast of a square root means 0
    if transform == "log":
        return np.exp(z)
    if transform == "log1p":
        return np.expm1(z)
    return z


def transform_problem(y: pd.Series, transform: str) -> Optional[str]:
    """Why `transform` cannot be used on these values, or None if it can."""
    low = float(np.nanmin(y))
    need = {"sqrt": (low >= 0, "0 or more"), "log": (low > 0, "above 0"), "log1p": (low > -1, "above -1")}
    if transform in need and not need[transform][0]:
        hint = " Try Log of (1 + value), which accepts zeros." if transform == "log" and low == 0 else ""
        return (f"{TRANSFORMS[transform]} needs every value to be {need[transform][1]}, but the smallest value "
                f"is {low:g}.{hint}")
    return None


def _model_input(df: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    data = df[["unique_id", "ds", "y"]].copy()
    data["y"] = apply_transform(data["y"].astype(float), cfg.transform)
    return data


# --------------------------------------------------------------------------------------
# Is there enough data?
# --------------------------------------------------------------------------------------
def test_length(cfg: BacktestConfig) -> int:
    """Rows held out by the back-test: the last window ends at the end of the series."""
    return cfg.horizon + cfg.step_size * (cfg.n_windows - 1)


def min_train_rows(cfg: BacktestConfig) -> Dict[str, int]:
    """Fewest training rows each library needs at the first cutoff."""
    need: Dict[str, int] = {}
    if cfg.stats_models:
        need["StatsForecast"] = max(cfg.season_length + 1, 8)
    if cfg.ml_models:
        # lags and differencing eat rows; keep at least 10 rows to fit the model on
        need["MLForecast"] = max(cfg.ml_lags) + int(cfg.ml_difference) + 10
    if cfg.neural_models:
        need["NeuralForecast"] = cfg.nn_input_size + cfg.horizon
    return need


def largest_horizon(n_rows: int, cfg: BacktestConfig) -> Optional[int]:
    """Largest horizon that leaves every library enough training rows (the step follows the
    horizon when they are equal), or None if even h=1 does not fit."""
    from dataclasses import replace
    for h in range(cfg.horizon - 1, 0, -1):
        trial = replace(cfg, horizon=h, step_size=h if cfg.step_size == cfg.horizon else cfg.step_size)
        train = n_rows - test_length(trial)
        if all(train >= need for need in min_train_rows(trial).values()):
            return h
    return None


def feasibility(n_rows: int, cfg: BacktestConfig) -> List[str]:
    """Problems that would stop the back-test, as sentences. An empty list means it can run."""
    problems: List[str] = []
    if not cfg.all_models:
        problems.append("No model is selected. Pick at least one model.")
    if cfg.horizon < 1 or cfg.n_windows < 1 or cfg.step_size < 1:
        problems.append("Horizon, number of windows and step size must all be at least 1.")
        return problems
    held_out = test_length(cfg)
    train = n_rows - held_out
    if train < 1:
        problems.append(f"The back-test holds out {held_out} rows (horizon {cfg.horizon} + "
                        f"{cfg.n_windows - 1} more window(s) × step {cfg.step_size}), but the series "
                        f"has only {n_rows}. Lower the horizon or the number of windows.")
        return problems
    for lib, need in min_train_rows(cfg).items():
        if train < need:
            max_h = largest_horizon(n_rows, cfg)
            hint = (f" With {cfg.n_windows} window(s) the largest horizon that fits is {max_h}."
                    if max_h else " Use fewer windows, a smaller horizon, or a shorter "
                    "season length / lag / input size.")
            problems.append(f"{lib} needs at least {need} training rows before the first window, but "
                            f"only {train} are left ({n_rows} rows - {held_out} held out).{hint}")
    return problems


def autoarima_minutes(n_rows: int) -> float:
    """Rough minutes for ONE AutoARIMA fit on n_rows. Measured on a laptop CPU (monthly sunspots: 600 rows
    2 s, 3265 rows 255 s), the time grows about with the cube of the length. The free cloud server is slower."""
    return 255 / 60 * (n_rows / 3265) ** 3


def slow_run_warnings(n_rows: int, cfg: BacktestConfig, extra_fits: int = 0) -> List[str]:
    """Warnings, as sentences, for settings that make a run very slow. extra_fits counts fits beyond the
    back-test windows (Simple mode refits the best model once on all the data)."""
    warnings_: List[str] = []
    if "AutoARIMA" in cfg.stats_models:
        fits = cfg.n_windows + extra_fits
        minutes = autoarima_minutes(n_rows) * fits
        if minutes >= 2:
            warnings_.append(
                f"AutoARIMA is slow on long series: with {n_rows:,} rows, each of its {fits} fits can take about "
                f"{autoarima_minutes(n_rows):.0f} minute(s), so this run may take {minutes:.0f} minutes or more "
                "(longer on the free cloud server). To speed it up, leave AutoARIMA out (AutoETS takes seconds "
                "here) or use fewer windows.")
    if cfg.neural_models and cfg.nn_max_steps > 1000:
        warnings_.append(f"{cfg.nn_max_steps} training steps per neural network is a lot on a CPU; 100-500 is "
                         "usually enough and much faster.")
    return warnings_


# --------------------------------------------------------------------------------------
# The three cross_validation calls
# --------------------------------------------------------------------------------------
def _stats_forecaster(cfg: BacktestConfig, names: List[str]):
    from statsforecast import StatsForecast
    from statsforecast.models import (AutoARIMA, AutoETS, AutoTheta, HistoricAverage,
                                      Naive, SeasonalNaive)
    m = cfg.season_length
    make = {
        "AutoARIMA": lambda: AutoARIMA(season_length=m),
        "AutoETS": lambda: AutoETS(season_length=m),
        "AutoTheta": lambda: AutoTheta(season_length=m),
        "SeasonalNaive": lambda: SeasonalNaive(season_length=m),
        "Naive": lambda: Naive(),
        "HistoricAverage": lambda: HistoricAverage(),
    }
    return StatsForecast(models=[make[name]() for name in names], freq=cfg.freq, n_jobs=1)


def _ml_forecaster(cfg: BacktestConfig, names: List[str]):
    from mlforecast import MLForecast
    from mlforecast.target_transforms import Differences
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    make = {
        "LightGBM": lambda: LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=15,
                                          min_child_samples=5, random_state=42, n_jobs=1, verbosity=-1),
        "XGBoost": lambda: XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=4,
                                        random_state=42, n_jobs=1),
        "RandomForest": lambda: RandomForestRegressor(n_estimators=200, max_depth=10,
                                                      random_state=42, n_jobs=1),
        "LinearRegression": lambda: LinearRegression(),
    }
    return MLForecast(
        models={name: make[name]() for name in names},
        freq=cfg.freq,
        lags=cfg.ml_lags,
        target_transforms=[Differences([1])] if cfg.ml_difference else None,
    )


def _neural_forecaster(cfg: BacktestConfig, names: List[str], callbacks: Optional[list] = None):
    from neuralforecast import NeuralForecast
    from neuralforecast.models import LSTM, MLP, NHITS, RNN
    try:  # same accelerator choice (and Mac thread fix) as the full_pipeline module
        from df_neuralforecast import default_accelerator
        accelerator = default_accelerator()
    except Exception:
        accelerator = "cpu"
    common = dict(h=cfg.horizon, input_size=cfg.nn_input_size, max_steps=cfg.nn_max_steps,
                  scaler_type="robust", random_seed=42, accelerator=accelerator,
                  enable_progress_bar=False, enable_model_summary=False, logger=False)
    if callbacks:
        common["callbacks"] = callbacks  # passed through to the Lightning Trainer
    make = {
        "NHITS": lambda: NHITS(**common),
        "MLP": lambda: MLP(**common, num_layers=2, hidden_size=64),
        "LSTM": lambda: LSTM(**common, encoder_hidden_size=32, decoder_hidden_size=32),
        "RNN": lambda: RNN(**common, encoder_hidden_size=32, decoder_hidden_size=32),
    }
    return NeuralForecast(models=[make[name]() for name in names], freq=cfg.freq)


# Each library's models are cross-validated one at a time (same forecasts as all at once, since the models
# are independent) so the app can say which model it is on. `step(model, fraction_done, detail)` reports.
StepFn = Callable[[str, float, str], None]
_CV_KEYS = ["unique_id", "ds", "cutoff", "y"]


def _one_by_one(names: List[str], run_one: Callable[[str], pd.DataFrame], step: StepFn) -> pd.DataFrame:
    merged = None
    for name in names:
        step(name, 0.0, "")
        out = run_one(name)
        out = out.reset_index() if "unique_id" not in out.columns else out
        out = out[[c for c in _CV_KEYS + [name] if c in out.columns]]
        merged = out if merged is None else merged.merge(out, on=_CV_KEYS, how="inner")
    return merged


def _stats_cv(df: pd.DataFrame, cfg: BacktestConfig, step: StepFn) -> pd.DataFrame:
    return _one_by_one(cfg.stats_models, lambda name: _stats_forecaster(cfg, [name]).cross_validation(
        df=df, h=cfg.horizon, n_windows=cfg.n_windows, step_size=cfg.step_size), step)


def _ml_cv(df: pd.DataFrame, cfg: BacktestConfig, step: StepFn) -> pd.DataFrame:
    # Recursive: one one-step model per window, fed its own forecasts across the horizon.
    return _one_by_one(cfg.ml_models, lambda name: _ml_forecaster(cfg, [name]).cross_validation(
        df=df, n_windows=cfg.n_windows, h=cfg.horizon, step_size=cfg.step_size, refit=True), step)


def _training_steps_callback(name: str, step: StepFn):
    """A Lightning callback reporting 'training step k of n' about 20 times per training."""
    import pytorch_lightning as pl

    class ReportSteps(pl.Callback):
        def on_train_batch_end(self, trainer, *args, **kwargs):
            done, total = trainer.global_step, max(int(trainer.max_steps or 0), 1)
            if done == total or done % max(1, total // 20) == 0:
                step(name, min(done / total, 1.0), f"training step {done} of {total}")
    return ReportSteps()


def _neural_cv(df: pd.DataFrame, cfg: BacktestConfig, step: StepFn) -> pd.DataFrame:
    # Direct multi-output: each network outputs the whole horizon. Trained once (refit=False) on the
    # data before the first window, then slid across the windows with the real history as input.
    return _one_by_one(cfg.neural_models, lambda name: _neural_forecaster(
        cfg, [name], callbacks=[_training_steps_callback(name, step)]).cross_validation(
        df=df, n_windows=cfg.n_windows, step_size=cfg.step_size), step)


LIBRARIES: List[Tuple[str, str, Callable]] = [
    ("StatsForecast", "stats_models", _stats_cv),
    ("MLForecast", "ml_models", _ml_cv),
    ("NeuralForecast", "neural_models", _neural_cv),
]


@dataclass
class Progress:
    """Where a back-test run is, for the progress bar."""
    library: str        # "StatsForecast", "MLForecast", "NeuralForecast" or "Scoring"
    model: str          # the model being run ("" while scoring)
    number: int         # this model's place in the run, from 1
    total: int          # models in the run
    detail: str         # e.g. "training step 120 of 300", or ""
    fraction: float     # of the whole run, 0 to 1


@dataclass
class BacktestResult:
    cv: pd.DataFrame                         # unique_id, ds, cutoff, y, one column per model
    errors: Dict[str, str]                   # library -> error message, for those that failed
    seconds: Dict[str, float]                # library -> run time
    family: Dict[str, str]                   # model -> library


def run_backtest(df: pd.DataFrame, cfg: BacktestConfig,
                 progress: Optional[Callable[[Progress], None]] = None) -> BacktestResult:
    """Run each library's cross_validation and merge the forecasts. A library that fails is
    reported in .errors; the others still count."""
    keys = ["unique_id", "ds", "cutoff", "y"]
    merged: Optional[pd.DataFrame] = None
    errors: Dict[str, str] = {}
    seconds: Dict[str, float] = {}
    family: Dict[str, str] = {}
    todo = [lib for lib in LIBRARIES if getattr(cfg, lib[1])]
    order = [m for _, attr, _ in todo for m in getattr(cfg, attr)]  # every model, in run order
    for lib, attr, fn in todo:
        def step(model: str, inner: float, detail: str, lib=lib):
            if progress:
                k = order.index(model)
                progress(Progress(lib, model, k + 1, len(order), detail, (k + inner) / len(order)))
        start = time.perf_counter()
        try:
            out = fn(_model_input(df, cfg), cfg, step)
            out = out.reset_index() if "unique_id" not in out.columns else out
            models = [m for m in getattr(cfg, attr) if m in out.columns]
            if not models:
                raise RuntimeError("cross_validation returned no forecasts.")
            out = out[keys + models].copy()
            for c in ["y", *models]:  # back to the data's units, so every metric is comparable
                out[c] = invert_transform(out[c].astype(float), cfg.transform)
            if out[models].isna().all().all():
                raise RuntimeError("every forecast is missing; check that the frequency matches the dates.")
            for m in models:
                family[m] = lib
            merged = out if merged is None else merged.merge(out, on=keys, how="inner")
        except Exception as e:  # one library failing must not sink the others
            msg = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
            errors[lib] = f"{type(e).__name__}: {msg}"
        seconds[lib] = time.perf_counter() - start
    if progress:
        progress(Progress("Scoring", "", len(order), len(order), "", 1.0))
    if merged is None:
        merged = pd.DataFrame(columns=keys)
    return BacktestResult(cv=merged.sort_values(["cutoff", "ds"]).reset_index(drop=True),
                          errors=errors, seconds=seconds, family=family)


# --------------------------------------------------------------------------------------
# Scoring and ranking
# --------------------------------------------------------------------------------------
def evaluate_backtest(result: BacktestResult, train_df: pd.DataFrame, season_length: int) -> pd.DataFrame:
    """Metrics per model and window: columns cutoff, metric, then one column per model.
    MASE is scaled by the seasonal-naive error of the data up to each cutoff."""
    from utilsforecast.evaluation import evaluate
    from utilsforecast.losses import mae, mase, rmse, smape

    models = list(result.family)
    if not models or result.cv.empty:
        return pd.DataFrame()
    cv = result.cv.copy()
    cv[models] = cv[models].astype(float)
    per_window = evaluate(
        cv,
        metrics=[mae, rmse, smape, partial(mase, seasonality=season_length)],
        models=models,
        train_df=train_df[["unique_id", "ds", "y"]],
    )
    names = {"mae": "MAE", "rmse": "RMSE", "smape": "sMAPE", "mase": "MASE"}
    per_window["metric"] = per_window["metric"].map(names)
    smape_rows = per_window["metric"] == "sMAPE"
    per_window.loc[smape_rows, models] *= 100  # fraction -> %
    return per_window.drop(columns="unique_id")


def leaderboard(per_window: pd.DataFrame, family: Dict[str, str], rank_metric: str) -> pd.DataFrame:
    """One row per model: each metric averaged over the windows, the spread of the ranking metric,
    how many windows the model won, and its rank (1 = best on rank_metric)."""
    if per_window.empty:
        return pd.DataFrame()
    models = list(family)
    mean = per_window.groupby("metric")[models].mean().T          # model x metric
    board = mean.reindex(columns=METRICS)
    board.columns = [f"{c}" for c in board.columns]
    rank_rows = per_window[per_window["metric"] == rank_metric].set_index("cutoff")[models]
    board[f"{rank_metric} std"] = rank_rows.std(axis=0, ddof=0)
    winners = rank_rows.idxmin(axis=1)
    board["Windows won"] = [int((winners == m).sum()) for m in board.index]
    board.insert(0, "Library", [family[m] for m in board.index])
    board = board.sort_values(rank_metric, na_position="last")
    board.insert(0, "Rank", board[rank_metric].rank(method="min").astype("Int64"))
    board.index.name = "Model"
    return board.reset_index()


# --------------------------------------------------------------------------------------
# Forecasting the future with one model
# --------------------------------------------------------------------------------------
def forecast_future(df: pd.DataFrame, cfg: BacktestConfig, model: str, library: str,
                    cv: Optional[pd.DataFrame] = None, coverage: float = 0.8) -> pd.DataFrame:
    """Fit `model` on the whole series and forecast cfg.horizon periods past its end.

    Returns ds, forecast and, when back-test forecasts `cv` are given, low/high: a likely range of
    forecast ± the size of miss the model stayed within `coverage` of the time in its back-test. It is
    model-agnostic and honest about past misses, but rough: it does not widen further ahead."""
    data = _model_input(df, cfg)
    if library == "StatsForecast":
        out = _stats_forecaster(cfg, [model]).forecast(df=data, h=cfg.horizon)
    elif library == "MLForecast":
        out = _ml_forecaster(cfg, [model]).fit(data).predict(h=cfg.horizon)
    elif library == "NeuralForecast":
        nf = _neural_forecaster(cfg, [model])
        nf.fit(df=data)
        out = nf.predict()
    else:
        raise ValueError(f"Unknown library '{library}'.")
    out = out.reset_index() if "unique_id" not in out.columns else out
    future = pd.DataFrame({"ds": pd.to_datetime(out["ds"]).to_numpy(),
                           "forecast": invert_transform(out[model].astype(float).to_numpy(), cfg.transform)})
    if cv is not None and model in cv.columns:
        misses = (cv["y"] - cv[model]).abs().dropna().to_numpy(dtype=float)
        if len(misses) >= 4:
            width = float(np.quantile(misses, coverage))
            future["low"] = future["forecast"] - width
            future["high"] = future["forecast"] + width
    return future
