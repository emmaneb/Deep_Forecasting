"""
simple_mode.py
The decisions the app makes for someone new to forecasting: which models to try, how to back-test them
on a series of any length, which one to keep, and how to describe the result in plain words.

No Streamlit in here: the app calls auto_config, then (after the back-test) headline and plain_name.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import pandas as pd

from benchmark import ML_MODELS, BacktestConfig, autoarima_minutes, min_train_rows, test_length

# Above this estimated run time, Simple mode leaves ARIMA out (the other methods take about a minute together).
MAX_ARIMA_MINUTES = 2

# Typical season length and horizon for a frequency (by its first letters)
FREQ_DEFAULTS = {"h": (24, 24), "D": (7, 14), "B": (5, 10), "W": (52, 8), "M": (12, 12),
                 "Q": (4, 4), "Y": (1, 3), "A": (1, 3)}
FREQ_UNITS = {"h": ("hour", "hours"), "D": ("day", "days"), "B": ("business day", "business days"),
              "W": ("week", "weeks"), "M": ("month", "months"), "Q": ("quarter", "quarters"),
              "Y": ("year", "years"), "A": ("year", "years")}

SIMPLE_LINEUP = {
    "stats_models": ["AutoARIMA", "AutoETS", "SeasonalNaive"],
    "ml_models": ["LightGBM"] if "LightGBM" in ML_MODELS else ["RandomForest"],
    "neural_models": ["NHITS"],
}

# Model -> (plain name, what it does in a few words)
PLAIN_NAMES: Dict[str, Tuple[str, str]] = {
    "AutoARIMA": ("ARIMA", "a classic statistical model of trends and repeating patterns"),
    "AutoETS": ("Exponential smoothing", "a statistical model that gives recent history the most weight"),
    "AutoTheta": ("Theta method", "a simple statistical trend model"),
    "SeasonalNaive": ("Same as last season", "repeats the values from one season earlier: the simple benchmark"),
    "Naive": ("Same as last value", "repeats the latest value"),
    "HistoricAverage": ("Long-run average", "forecasts the average of all past values"),
    "LightGBM": ("Machine learning (LightGBM)", "decision trees that learn from recent values"),
    "XGBoost": ("Machine learning (XGBoost)", "decision trees that learn from recent values"),
    "RandomForest": ("Machine learning (random forest)", "many decision trees that learn from recent values"),
    "LinearRegression": ("Linear regression", "a straight-line model of recent values"),
    "NHITS": ("Neural network (N-HiTS)", "a deep-learning model that learns patterns at several time scales"),
    "MLP": ("Neural network (MLP)", "a basic deep-learning model"),
    "LSTM": ("Neural network (LSTM)", "a deep-learning model with a memory of the past"),
    "RNN": ("Neural network (RNN)", "a deep-learning model that reads the history step by step"),
}


def freq_defaults(freq: Optional[str]) -> Tuple[int, int]:
    f = (freq or "MS").upper()
    for prefix, values in FREQ_DEFAULTS.items():
        if f.startswith(prefix.upper()):
            return values
    return 12, 12


def freq_unit(freq: Optional[str], n: int = 2) -> str:
    f = (freq or "").upper()
    for prefix, (one, many) in FREQ_UNITS.items():
        if f.startswith(prefix.upper()):
            return one if n == 1 else many
    return "period" if n == 1 else "periods"


def plain_name(model: str, season_length: int = 12) -> str:
    if model == "SeasonalNaive" and season_length <= 1:
        return PLAIN_NAMES["Naive"][0]
    return PLAIN_NAMES.get(model, (model, ""))[0]


def plain_description(model: str, season_length: int = 12) -> str:
    if model == "SeasonalNaive" and season_length <= 1:
        return PLAIN_NAMES["Naive"][1]
    return PLAIN_NAMES.get(model, ("", ""))[1]


# --------------------------------------------------------------------------------------
# Choosing the setup automatically
# --------------------------------------------------------------------------------------
def max_simple_horizon(n_rows: int) -> int:
    """The longest forecast offered: a third of the history, so there is data left to test on."""
    return max(1, n_rows // 3)


def auto_config(n_rows: int, freq: str, horizon: int, metadata: Optional[dict] = None) -> Tuple[Optional[BacktestConfig], List[str]]:
    """The richest back-test that fits the data: three windows if possible, every library that has enough
    history, the seasonal pattern if there are enough seasons. Returns (config, plain notes) or (None, notes)."""
    metadata = metadata or {}
    m_default, _ = freq_defaults(freq)
    m = int(metadata.get("season_length", m_default))
    notes: List[str] = []
    for season in ([m, 1] if m > 1 else [1]):
        for n_windows in (3, 2, 1):
            cfg = BacktestConfig(
                freq=freq, season_length=season, horizon=horizon, n_windows=n_windows, step_size=horizon,
                stats_models=list(SIMPLE_LINEUP["stats_models"]), ml_models=list(SIMPLE_LINEUP["ml_models"]),
                neural_models=list(SIMPLE_LINEUP["neural_models"]),
                ml_lags=sorted({1, season}) if season > 1 else [1, 2, 3], ml_difference=True,
                nn_input_size=max(2 * horizon, 2 * season if season <= 60 else 0), nn_max_steps=200,
                rank_metric="MASE", top_k=3,
            )
            train = n_rows - test_length(cfg)
            if train < min_train_rows(replace(cfg, ml_models=[], neural_models=[]))["StatsForecast"]:
                continue                                    # not even the statistical models fit
            dropped = []
            if train < min_train_rows(cfg).get("MLForecast", 0):   # fewer lags, then give up on ML
                cfg.ml_lags = [1, 2, 3]
                if train < min_train_rows(cfg)["MLForecast"]:
                    cfg.ml_models = []
                    dropped.append("machine learning")
            if train < min_train_rows(cfg).get("NeuralForecast", 0):  # shorter lookback, then give up
                cfg.nn_input_size = max(horizon, 4)
                if train < min_train_rows(cfg)["NeuralForecast"]:
                    cfg.neural_models = []
                    dropped.append("neural network")
            if season != m:
                notes.append(f"Your data covers less than two full cycles of its repeating pattern "
                             f"(every {m} {freq_unit(freq, m)}), so the methods could not learn that pattern.")
            if n_windows < 3:
                notes.append(f"Your data is short, so each method was tested on {n_windows} past "
                             f"period{'s' if n_windows > 1 else ''} instead of 3.")
            if dropped:
                notes.append(f"There is not enough history to try {' or '.join(dropped)} methods; "
                             "the statistical methods were tried.")
            arima_minutes = autoarima_minutes(n_rows) * (n_windows + 1)  # the test periods + the final forecast
            if "AutoARIMA" in cfg.stats_models and arima_minutes >= MAX_ARIMA_MINUTES:
                cfg.stats_models.remove("AutoARIMA")
                notes.append(f"ARIMA was left out: on a history this long ({n_rows:,} {freq_unit(freq, n_rows)}) it "
                             f"would take about {arima_minutes:.0f} minutes, while the other methods take about a "
                             "minute together. To include it anyway, switch to I know forecasting.")
            return cfg, notes
    return None, [f"Your data is too short to forecast {horizon} {freq_unit(freq, horizon)} ahead and still "
                  "test the methods on the past. Choose a shorter forecast or add more history."]


# --------------------------------------------------------------------------------------
# The result in plain words
# --------------------------------------------------------------------------------------
@dataclass
class Headline:
    best: str
    typical_error: float            # MAE, in the units of the data
    typical_error_pct: float        # sMAPE, %
    vs_benchmark: Optional[float]   # share by which the best beats "same as last season" (MAE), or None
    confidence: str                 # High / Medium / Low
    confidence_reason: str
    runner_up: Optional[str] = None
    notes: List[str] = field(default_factory=list)


def headline(board: pd.DataFrame, per_window: pd.DataFrame, season_length: int) -> Headline:
    """The best model on MASE and how far to trust that choice, from the leaderboard."""
    best = board.iloc[0]
    runner = board.iloc[1] if len(board) > 1 else None
    n_windows = int(per_window["cutoff"].nunique())
    vs = None
    bench = board[board["Model"] == "SeasonalNaive"]
    if len(bench) and best["Model"] != "SeasonalNaive" and bench["MAE"].iloc[0] > 0:
        vs = float(1 - best["MAE"] / bench["MAE"].iloc[0])

    won = int(best["Windows won"])
    gap = (float(runner["MASE"]) - float(best["MASE"])) / float(best["MASE"]) if runner is not None and best["MASE"] > 0 else 1.0
    if n_windows == 1:
        conf, why = "Low", "the data was long enough for only one test period"
    elif won > n_windows / 2 and gap >= 0.10:
        conf, why = "High", (f"it was the most accurate in {won} of {n_windows} test periods and clearly ahead of the next method")
    elif gap < 0.05 or won <= 1:
        conf, why = "Low", (f"it won {won} of {n_windows} test periods and the next method was "
                            f"{'almost as good' if gap < 0.05 else 'better in other periods'}")
    else:
        conf, why = "Medium", f"it was the most accurate on average and won {won} of {n_windows} test periods"
    return Headline(best=best["Model"], typical_error=float(best["MAE"]), typical_error_pct=float(best["sMAPE"]),
                    vs_benchmark=vs, confidence=conf, confidence_reason=why,
                    runner_up=None if runner is None else runner["Model"])


def plain_ranking(board: pd.DataFrame, season_length: int) -> pd.DataFrame:
    """The leaderboard with plain names and only the numbers a non-specialist needs."""
    return pd.DataFrame({
        "Rank": board["Rank"],
        "Method": [plain_name(m, season_length) for m in board["Model"]],
        "What it does": [plain_description(m, season_length) for m in board["Model"]],
        "Typical error": board["MAE"].round(2),
        "Typical error (%)": board["sMAPE"].round(1),
        "Test periods won": board["Windows won"],
    })
