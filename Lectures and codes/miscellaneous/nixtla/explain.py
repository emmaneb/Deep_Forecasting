"""
explain.py
"Explain the results": Claude reads a back-test's leaderboard and writes a plain-language narrative.

What is sent: a text brief with summary statistics of the series (not the data itself), the back-test
settings and the scores (build_brief). Nothing else leaves the app. The brief is shown in the app, so
users can see exactly what was sent.

No Streamlit in here: the app calls build_brief, then stream_explanation, and shows the text.
"""

from __future__ import annotations

from typing import Dict, Iterator, Optional

import numpy as np
import pandas as pd

MODEL = "claude-opus-5-5"

AUDIENCE_STUDENT = "Forecasting student"
AUDIENCE_PLAIN = "Non-technical reader"

# Per audience: who reads it, and the sections to write (the shared rules are in SYSTEM_PROMPT).
AUDIENCES = {
    AUDIENCE_STUDENT: """The reader is a student in a time-series forecasting course: they know what ARIMA, ETS, \
gradient boosting and neural networks are. Use the technical terms and the metric names.

Cover these, in this order, each under a short markdown heading:
1. Verdict: which model or models did best on the ranking metric, by how much, and how sure one can be.
2. What the scores say: how the models compare, which beat the seasonal naive benchmark, which struggled.
3. Consistency: how the ranking held up across the windows (windows won, spread).
4. Why: plausible reasons tied to the series (trend, seasonality, length) and to how each library was run \
(for example tree models with or without differencing, networks trained once on few rows). Present these as \
likely explanations, not facts.
5. Next steps: two to four concrete things to try or check.

Write 250-450 words.""",
    AUDIENCE_PLAIN: """The reader has no statistics background (for example a small-business owner or a manager) \
and uploaded their own data to get a forecast. The app tried several methods, tested each on past periods it had \
not seen, kept the most accurate one and used it for the forecast in the brief. Write for them:
- Use the plain method names from the brief, never the code names (say "Exponential smoothing", not "AutoETS").
- No metric names or abbreviations (no MAE, RMSE, sMAPE, MASE, "back-test", "cutoff", "horizon"). Say "typical \
error", "off by about ...", "test periods", "how far ahead".
- Give amounts in the units of their data, rounded sensibly, and dates as months or days they recognise.

Cover these, in this order, each under a short markdown heading:
1. The short answer: what the forecast says in one or two sentences (level, direction, the range).
2. How accurate it is: the typical error of the chosen method in their units and in percent, and how much better it \
did than the simple "same as last season" (or "same as last value") benchmark.
3. How much to trust it: how consistently the chosen method won across the test periods, whether another method \
came close, and what the likely range means.
4. What could change it: one to three things in the data (the trend, the repeating pattern, unusual periods) that \
the forecast depends on.
5. What you could do next: two or three practical steps (for example add more history, check unusual periods, \
re-run when new data arrives).

Write 200-350 words.""",
}

SYSTEM_PROMPT = """You explain the results of a time-series forecasting back-test run in a Streamlit app. The user \
gives you a brief: a summary of the series, the back-test setup, the scores of every model and sometimes the \
forecast of the chosen model. Your answer is shown in the app's "Explain the results" panel.

Ground every claim in the brief and quote the figures you rely on. Do not invent numbers, dates, model settings \
or properties of the series that the brief does not give. When models are close (their average scores differ by \
less than the spread across windows, or they split the windows between them), say that the ranking between them \
is not reliable instead of naming a clear winner.

How to read the metrics: lower is better on all four. MAE and RMSE are in the units of the data; RMSE punishes \
large misses more. sMAPE is a percentage from 0 to 100. MASE is the model's error divided by the error a seasonal \
naive forecast makes on the training data (in-sample): below 1 means smaller errors than that benchmark had \
in-sample, and out of sample even the SeasonalNaive model can score above 1. To judge whether a model beats the \
seasonal naive benchmark, compare it with the SeasonalNaive row when there is one.

The user message says who the reader is and which sections to write. Use plain markdown: a short heading per \
section, short paragraphs, a few bullets. No tables, no title line and no emojis."""


class ExplanationError(RuntimeError):
    """A failure to show to the user as is."""


def _series_traits(data: pd.DataFrame, season_length: int) -> Dict[str, str]:
    """A few descriptive numbers that help explain why some models win."""
    y = data["y"].to_numpy(dtype=float)
    traits = {
        "rows": str(len(y)),
        "first date": str(data["ds"].iloc[0].date()),
        "last date": str(data["ds"].iloc[-1].date()),
        "mean": f"{y.mean():.4g}",
        "std": f"{y.std():.4g}",
        "min / max": f"{y.min():.4g} / {y.max():.4g}",
    }
    m = season_length if 1 < season_length <= len(y) // 2 else max(1, len(y) // 10)
    first, last = y[:m].mean(), y[-m:].mean()
    if first != 0:
        traits[f"change in level (mean of the last {m} vs the first {m} rows)"] = f"{(last / first - 1):+.1%}"
    if season_length > 1 and len(y) >= 2 * season_length:
        # Share of the variance of the de-trended series explained by the average seasonal profile.
        trend = pd.Series(y).rolling(season_length, center=True, min_periods=1).mean().to_numpy()
        detrended = y - trend
        profile = pd.Series(detrended).groupby(np.arange(len(y)) % season_length).transform("mean").to_numpy()
        var = detrended.var()
        if var > 0:
            traits[f"seasonal strength at period {season_length} (0-1)"] = f"{max(0.0, 1 - (detrended - profile).var() / var):.2f}"
    return traits


def build_brief(series_label: str, data: pd.DataFrame, cfg, board: pd.DataFrame, per_window: pd.DataFrame,
                errors: Dict[str, str], rank_metric: str, plain_names: Optional[Dict[str, str]] = None,
                future: Optional[pd.DataFrame] = None, future_model: Optional[str] = None) -> str:
    """The text sent to Claude: everything it needs, and no raw data. plain_names (model -> plain name) and
    the chosen model's future forecast are added for the non-technical reader."""
    lines = [f"## Series: {series_label}"]
    lines += [f"- {k}: {v}" for k, v in _series_traits(data, cfg.season_length).items()]
    lines += [f"- frequency: {cfg.freq}", f"- season length: {cfg.season_length}", ""]

    cutoffs = sorted(pd.to_datetime(per_window["cutoff"].unique()))
    lines += [
        "## Back-test setup",
        f"- {cfg.n_windows} rolling window(s), horizon h = {cfg.horizon}, step {cfg.step_size} between cutoffs",
        f"- cutoffs (last training date of each window): {', '.join(str(c.date()) for c in cutoffs)}",
        *([f"- Target transform: {cfg.transform}. Every model was trained on the transformed series and its "
            "forecasts transformed back, so all metrics are in the original units."]
          if getattr(cfg, "transform", "none") != "none" else []),
        f"- StatsForecast models are refit at every cutoff (season length {cfg.season_length}).",
        f"- MLForecast models are refit at every cutoff on lags {cfg.ml_lags}"
        f"{' of the first difference of y' if cfg.ml_difference else ' of y (no differencing)'}, "
        "and forecast recursively.",
        f"- NeuralForecast networks are trained once, before the first window (input size {cfg.nn_input_size}, "
        f"{cfg.nn_max_steps} training steps), and output the whole horizon at once.",
        "",
        f"## Leaderboard: metrics averaged over the windows, ranked by {rank_metric}",
        "(sMAPE in %; '{m} std' is the spread of the ranking metric across windows; 'Windows won' counts the "
        "windows where the model had the lowest ranking metric)".replace("{m}", rank_metric),
        board.round(4).to_string(index=False),
        "",
        f"## {rank_metric} in each window",
    ]
    table = per_window[per_window["metric"] == rank_metric].drop(columns="metric").copy()
    table["cutoff"] = pd.to_datetime(table["cutoff"]).dt.date
    lines.append(table.set_index("cutoff").round(4).to_string())
    if plain_names:
        lines += ["", "## Plain names of the methods (use these for this reader)"]
        lines += [f"- {model}: {name}" for model, name in plain_names.items()]
    if future is not None and future_model:
        lines += ["", f"## Forecast of the chosen model ({future_model}), fitted on all the data",
                  f"- {len(future)} periods from {future['ds'].iloc[0].date()} to {future['ds'].iloc[-1].date()}",
                  f"- last actual value: {data['y'].iloc[-1]:.4g} on {data['ds'].iloc[-1].date()}",
                  f"- forecast: first {future['forecast'].iloc[0]:.4g}, last {future['forecast'].iloc[-1]:.4g}, "
                  f"average {future['forecast'].mean():.4g}, min {future['forecast'].min():.4g}, max {future['forecast'].max():.4g}"]
        if "low" in future:
            width = float((future["high"] - future["forecast"]).iloc[0])
            lines.append(f"- likely range: the forecast plus or minus {width:.4g} (the model's misses stayed within "
                         "this 80% of the time in the test periods; it does not widen further ahead)")
        same_period = data[data["ds"].isin(future["ds"] - pd.DateOffset(years=1))]
        if len(same_period) == len(future):
            lines.append(f"- same periods one year earlier: average {same_period['y'].mean():.4g}")
    if errors:
        lines += ["", "## Libraries that failed (left out of the leaderboard)"]
        lines += [f"- {lib}: {err}" for lib, err in errors.items()]
    return "\n".join(lines)


def stream_explanation(api_key: str, brief: str, audience: str) -> Iterator[str]:
    """Yield the explanation as Claude writes it. Raises ExplanationError with a readable message."""
    try:
        import anthropic
    except ImportError:
        raise ExplanationError("The `anthropic` package is not installed: `pip install anthropic`.")

    client = anthropic.Anthropic(api_key=api_key, timeout=180.0)
    request = f"{AUDIENCES.get(audience, '')}\n\nExplain these back-test results.\n\n{brief}"
    try:
        with client.beta.messages.stream(
            model=MODEL,
            max_tokens=16000,
            output_config={"effort": "medium"},
            # If the model declines, the API retries on its default fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": request}],
        ) as stream:
            for text in stream.text_stream:
                yield text
            final = stream.get_final_message()
    except anthropic.AuthenticationError:
        raise ExplanationError("The API key was rejected. Check ANTHROPIC_API_KEY in the app's secrets.")
    except anthropic.PermissionDeniedError:
        raise ExplanationError("This API key may not use this model. Check the key's workspace in the Claude Console.")
    except anthropic.RateLimitError:
        raise ExplanationError("Rate limit or spend limit reached on this API key. Try again in a minute.")
    except anthropic.BadRequestError as e:
        message = getattr(e, "message", str(e))
        if "credit" in message.lower() or "billing" in message.lower():
            raise ExplanationError("The API account is out of credit. Add credit in the Claude Console.")
        raise ExplanationError(f"The request was rejected: {message}")
    except anthropic.APIStatusError as e:
        raise ExplanationError(f"The Claude API returned an error ({e.status_code}). Try again shortly.")
    except anthropic.APIConnectionError:
        raise ExplanationError("Could not reach the Claude API. Check the internet connection.")

    if final.stop_reason == "refusal":
        raise ExplanationError("Claude declined to explain these results.")
    if final.stop_reason == "max_tokens":
        yield "\n\n*(The explanation was cut off.)*"
