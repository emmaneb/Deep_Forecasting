"""
Time Series Forecasting App with Streamlit
Supports StatsForecast, MLForecast, and NeuralForecast modules
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
import sys
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

# Add the full_pipeline directory to path to import forecasting modules
pipeline_path = Path(__file__).parent / 'full_pipeline'
sys.path.insert(0, str(pipeline_path))

# Import forecasting modules
try:
    from df_statsforecast import StatsforecastForecaster, train_test_split_ts
    STATSFORECAST_AVAILABLE = True
except ImportError as e:
    STATSFORECAST_AVAILABLE = False
    st.error(f"StatsForecast module not available: {e}")

try:
    from df_mlforecast import MLForecastForecaster
    MLFORECAST_AVAILABLE = True
except ImportError as e:
    MLFORECAST_AVAILABLE = False
    st.error(f"MLForecast module not available: {e}")

try:
    from df_neuralforecast import NeuralForecastForecaster
    NEURALFORECAST_AVAILABLE = True
except ImportError as e:
    NEURALFORECAST_AVAILABLE = False
    st.error(f"NeuralForecast module not available: {e}")

# Input checks and the multi-model back-test (no Streamlit inside, testable on their own)
from data_checks import DataError, PreparedSeries, guess_columns, prepare_series, read_csv_safely
from benchmark import (BacktestConfig, METRICS, METRIC_HELP, ML_MODELS, NEURAL_MODELS, STATS_MODELS,
                       evaluate_backtest, feasibility, forecast_future, largest_horizon, leaderboard,
                       Progress, TRANSFORMS, TRANSFORM_HELP, apply_transform, autoarima_minutes, run_backtest,
                       slow_run_warnings, test_length, transform_problem)

# "Explain the results": Claude writes a narrative of the leaderboard (needs ANTHROPIC_API_KEY)
from explain import (AUDIENCE_PLAIN, AUDIENCE_STUDENT, MODEL as EXPLAIN_MODEL, ExplanationError, build_brief,
                     stream_explanation)
# Simple mode: the app picks the setup and the model, and says it in plain words
from themes import UPLOAD_LOOKS, Theme, banner_html, css as theme_css, logo_svg, theme_for
from simple_mode import (auto_config, freq_defaults, freq_unit, headline, max_simple_horizon, plain_description,
                         plain_name, plain_ranking)

# Import sample data
try:
    from sample_data import DATASETS, get_sample_data
    SAMPLE_DATA_AVAILABLE = True
except ImportError:
    SAMPLE_DATA_AVAILABLE = False
    st.warning("Sample data module not available. Only file upload will work.")


# Page configuration
st.set_page_config(
    page_title="Time Series Forecasting App",
    page_icon=":material/show_chart:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Model configurations
STATSFORECAST_MODELS = [
    'arima', 'auto_arima', 'auto_ets', 'naive', 'seasonal_naive', 'rw_drift'
]

MLFORECAST_MODELS = [
    'xgboost', 'lightgbm', 'random_forest', 'catboost', 'linear'
]

NEURALFORECAST_MODELS = [
    'mlp', 'rnn', 'lstm', 'gru'
]

RECURRENT_MODELS = ['rnn', 'lstm', 'gru']

# Frequency options
FREQUENCY_OPTIONS = {
    'Hourly': 'H',
    'Daily': 'D',
    'Weekly': 'W',
    'Monthly (Start)': 'MS',
    'Monthly (End)': 'M',
    'Quarterly (Start)': 'QS',
    'Quarterly (End)': 'Q',
    'Yearly (Start)': 'YS',
    'Yearly (End)': 'Y'
}


def initialize_session_state():
    """Initialize session state variables"""
    if 'forecast_results' not in st.session_state:
        st.session_state.forecast_results = None
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'current_data' not in st.session_state:
        st.session_state.current_data = None



def plot_time_series(df: pd.DataFrame, title: str = "Time Series Data"):
    """Plot time series using Plotly"""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df['ds'],
        y=df['y'],
        mode='lines',
        name='Actual',
        line=dict(color=active_theme().primary, width=2)
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Value",
        hovermode='x unified',
        template='plotly_white',
        height=400
    )

    return fig


def plot_forecast_results(results: Dict[str, Any], title: str = "Forecast Results"):
    """Plot forecast vs actual values"""
    forecasts_df = results['forecasts'].copy()

    fig = go.Figure()

    # Only plot if we have actual values (not NaN)
    if 'y_true' in forecasts_df.columns and not forecasts_df['y_true'].isna().all():
        # Plot actual values
        fig.add_trace(go.Scatter(
            x=forecasts_df['ds'],
            y=forecasts_df['y_true'],
            mode='lines+markers',
            name='Actual',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=6)
        ))

    # Plot predictions
    fig.add_trace(go.Scatter(
        x=forecasts_df['ds'],
        y=forecasts_df['y_pred'],
        mode='lines+markers',
        name='Forecast',
        line=dict(color='#ff7f0e', width=2, dash='dash'),
        marker=dict(size=6, symbol='diamond')
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Value",
        hovermode='x unified',
        template='plotly_white',
        height=500,
        showlegend=True
    )

    return fig


def display_metrics(metrics: Dict[str, float]):
    """Display metrics in columns"""
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="MAE (Mean Absolute Error)",
            value=f"{metrics['mae']:.4f}",
            help="Average absolute difference between predicted and actual values"
        )

    with col2:
        st.metric(
            label="RMSE (Root Mean Squared Error)",
            value=f"{metrics['rmse']:.4f}",
            help="Square root of average squared differences (penalizes larger errors)"
        )

    with col3:
        st.metric(
            label="MAPE (Mean Absolute % Error)",
            value=f"{metrics['mape']:.2f}%",
            help="Average percentage error (scale-independent metric)"
        )


def fix_forecast_actuals(results: Dict[str, Any], test_df: pd.DataFrame, horizon: int) -> Dict[str, Any]:
    """
    Fix actual values in forecast results by properly aligning with test data.
    This completely rebuilds the forecasts DataFrame to ensure correct alignment.
    """
    if results is None or test_df is None:
        return results

    forecasts_df = results['forecasts'].copy()

    # Get the first 'horizon' rows from test data
    test_subset = test_df.head(horizon).reset_index(drop=True)

    # Determine how many values we can match
    n_match = min(len(forecasts_df), len(test_subset))

    # Create a new dataframe with correct alignment
    new_forecasts = pd.DataFrame({
        'ds': test_subset['ds'].iloc[:n_match].values,
        'y_true': test_subset['y'].iloc[:n_match].values,
        'y_pred': forecasts_df['y_pred'].iloc[:n_match].values
    })

    # Add unique_id if it exists
    if 'unique_id' in forecasts_df.columns:
        new_forecasts['unique_id'] = forecasts_df['unique_id'].iloc[:n_match].values

    # Recalculate metrics with correct alignment
    actuals = new_forecasts['y_true'].values
    predictions = new_forecasts['y_pred'].values

    errors = actuals - predictions
    metrics = {
        'mae': float(np.mean(np.abs(errors))),
        'rmse': float(np.sqrt(np.mean(errors ** 2))),
        'mape': float(np.mean(np.abs(errors / actuals)) * 100) if np.all(actuals != 0) else np.nan
    }

    return {
        'forecasts': new_forecasts,
        'metrics': metrics
    }


def run_forecast(
    module_type: str,
    model_type: str,
    strategy: str,
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame],
    params: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Run forecasting based on selected module and strategy"""

    try:
        # Create forecaster based on module type
        if module_type == "StatsForecast":
            if not STATSFORECAST_AVAILABLE:
                st.error("StatsForecast module is not available")
                return None

            forecaster = StatsforecastForecaster(
                model_type=model_type,
                freq=params['freq'],
                season_length=params['season_length'],
                **params.get('model_params', {})
            )

        elif module_type == "MLForecast":
            if not MLFORECAST_AVAILABLE:
                st.error("MLForecast module is not available")
                return None

            forecaster = MLForecastForecaster(
                model_type=model_type,
                freq=params['freq'],
                lags=params.get('lags'),
                **params.get('model_params', {})
            )

        elif module_type == "NeuralForecast":
            if not NEURALFORECAST_AVAILABLE:
                st.error("NeuralForecast module is not available")
                return None

            forecaster = NeuralForecastForecaster(
                model_type=model_type,
                freq=params['freq'],
                input_size=params.get('input_size', 12),
                horizon=params['horizon'],
                **params.get('model_params', {})
            )

        else:
            st.error(f"Unknown module type: {module_type}")
            return None

        # Run forecast based on strategy
        # Note: Data is already in standard format with columns 'ds' and 'y'
        if strategy == "One-step forecast":
            if test_df is None:
                st.error("Test data is required for one-step forecasting")
                return None
            results = forecaster.one_step_forecast(
                train_df,
                test_df,
                target_col='y',
                date_col='ds',
                unique_id='1'
            )

        elif strategy == "Multi-step recursive":
            if module_type == "NeuralForecast" and model_type in RECURRENT_MODELS:
                results = forecaster.multi_step_forecast(
                    train_df,
                    params['horizon'],
                    target_col='y',
                    date_col='ds',
                    unique_id='1',
                    test_df=test_df,
                    use_recurrent=True
                )
            else:
                results = forecaster.multi_step_forecast(
                    train_df,
                    params['horizon'],
                    target_col='y',
                    date_col='ds',
                    unique_id='1',
                    test_df=test_df
                )

        elif strategy == "Multi-output direct":
            # Check if multi-output is supported
            if module_type == "StatsForecast":
                st.error("Multi-output forecasting is not supported for StatsForecast models. "
                        "Statistical models (ARIMA/ETS) can only do recursive forecasting. "
                        "Please select 'Multi-step recursive' or use ML/Neural models.")
                return None

            results = forecaster.multi_output_forecast(
                train_df,
                params['horizon'],
                target_col='y',
                date_col='ds',
                unique_id='1',
                test_df=test_df
            )

        else:
            st.error(f"Unknown strategy: {strategy}")
            return None

        # Fix actual values alignment for multi-step and multi-output strategies
        if strategy in ["Multi-step recursive", "Multi-output direct"] and test_df is not None:
            results = fix_forecast_actuals(results, test_df, params['horizon'])

        return results

    except NotImplementedError as e:
        st.error(f"{str(e)}")
        return None
    except Exception as e:
        st.error(f"Error during forecasting: {e}")
        st.exception(e)
        return None



# ======================================================================================
# Data loading shared by both modes (validated by data_checks.py)
# ======================================================================================
@st.cache_data(show_spinner=False, max_entries=10)
def read_csv_cached(raw: bytes):
    """Parse uploaded bytes once per file, not on every rerun."""
    return read_csv_safely(raw)


def keep_valid(key: str, options: list, fallback):
    """Before a keyed selectbox is drawn: drop a stored value that is no longer an option
    (another file, a loaded configuration), so Streamlit never sees an invalid value."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = fallback


SOURCE_LABELS_SIMPLE = {"Upload CSV": "Upload my own file (CSV)", "Sample Dataset": "Try an example"}


def sidebar_data(simple: bool = False) -> Optional[Tuple[PreparedSeries, dict, str]]:
    """Section 1 of the sidebar. Returns (prepared series, sample metadata, data signature),
    or None when there is no usable data yet. Every problem is reported, never raised."""
    st.sidebar.subheader("1. Your data" if simple else "1. Data Source")
    # The two levels label the options differently, and a radio whose labels change between runs shows no
    # selection. So each level has its own radio, and both mirror the shared setting cfg_data_source
    # (which the saved configuration and the theme read).
    st.session_state.setdefault("cfg_data_source", "Sample Dataset")
    widget_key = "data_source_simple" if simple else "data_source_expert"
    st.session_state[widget_key] = st.session_state["cfg_data_source"]
    source = st.sidebar.radio(
        "Where is your data?" if simple else "Choose data source:", ["Upload CSV", "Sample Dataset"],
        key=widget_key, format_func=(SOURCE_LABELS_SIMPLE.get if simple else str),
        on_change=lambda: st.session_state.update(cfg_data_source=st.session_state[widget_key]),
        help="Upload your own CSV file or use a pre-loaded example dataset")

    metadata: dict = {}
    notes: List[str] = []
    if source == "Sample Dataset":
        if not SAMPLE_DATA_AVAILABLE:
            st.sidebar.error("Sample data module not available")
            return None
        names = list(DATASETS.keys())
        keep_valid("cfg_dataset", names, names[0])
        name = st.sidebar.selectbox("Example:" if simple else "Select dataset:", names, key="cfg_dataset",
                                    help="Pre-loaded example datasets")
        raw, metadata = get_sample_data(name)
        date_col, value_col, signature = "ds", "y", f"sample:{name}"
        st.sidebar.info(metadata['description'])
    else:
        uploaded = st.sidebar.file_uploader(
            "Upload CSV file", type=["csv", "txt"], key="csv_upload",
            help=("A spreadsheet saved as CSV with one column of dates and one column of numbers. "
                  "In Excel: File → Save As → CSV." if simple else
                  "A CSV with a date column and a numeric column. Comma, semicolon, tab or | delimited."))
        if uploaded is not None:
            upload_look_picker()
        wanted = st.session_state.get("cfg_csv_name")
        if uploaded is None:
            if wanted:
                st.sidebar.info(f"The loaded configuration was saved with **{wanted}**. Upload it again.")
            return None
        try:
            raw, notes = read_csv_cached(uploaded.getvalue())
        except DataError as e:
            st.sidebar.error("The file could not be used.")
            st.error(f"**{uploaded.name}**: {e}")
            return None
        if wanted and wanted != uploaded.name:
            notes = notes + [f"The loaded configuration was saved with '{wanted}', not '{uploaded.name}'."]

        columns = raw.columns.tolist()
        guess_date, guess_value = guess_columns(raw)
        # The guesses only pre-fill the two boxes; the boxes are always shown so the user can correct them.
        if guess_date is None:
            st.warning(f"**No date column was recognised** in {uploaded.name}. Choose the column that holds the "
                       "dates in the sidebar. If none does, add a column of dates such as 2024-01-31.")
        if guess_value is None:
            st.warning(f"**No column of numbers was recognised** in {uploaded.name}. Choose the column you want "
                       "to forecast in the sidebar.")
        keep_valid("cfg_date_col", columns, guess_date or columns[0])
        keep_valid("cfg_value_col", columns,
                   guess_value or next((c for c in columns if c != st.session_state["cfg_date_col"]), columns[0]))
        date_col = st.sidebar.selectbox("Which column has the dates?" if simple else "Select date column:",
                                        columns, key="cfg_date_col")
        value_col = st.sidebar.selectbox("Which column do you want to forecast?" if simple else "Select value column:",
                                         columns, key="cfg_value_col")
        signature = f"csv:{uploaded.name}:{uploaded.size}:{date_col}:{value_col}"
        st.session_state["cfg_csv_name"] = uploaded.name

    try:
        prepared = prepare_series(raw, date_col, value_col)
    except DataError as e:
        st.sidebar.error("The data could not be used.")
        st.error(f"{e}")
        return None
    prepared.warnings = notes + prepared.warnings
    st.sidebar.success(f"Loaded {len(prepared.df)} rows")
    return prepared, metadata, signature


def show_data_overview(data: pd.DataFrame, data_notes: List[str], title: str = "Data Overview"):
    st.header(title)
    if data_notes:
        with st.expander(f"{len(data_notes)} data check note(s): what was cleaned", expanded=True):
            for note in data_notes:
                st.write(f"- {note}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observations", len(data))
    c2.metric("From", str(data['ds'].min().date()))
    c3.metric("To", str(data['ds'].max().date()))
    c4.metric("Mean (std)", f"{data['y'].mean():.2f} ({data['y'].std():.2f})")
    st.plotly_chart(plot_time_series(data), width="stretch")


# ======================================================================================
# Mode 1: compare many models with rolling back-tests (benchmark.py)
# ======================================================================================
# BacktestConfig field -> the session-state key of the widget that sets it.
# Saving reads these keys; loading writes them before the widgets are drawn.
CFG_KEYS = {
    "data_source": "cfg_data_source", "dataset_name": "cfg_dataset", "csv_name": "cfg_csv_name",
    "date_col": "cfg_date_col", "value_col": "cfg_value_col",
    "freq": "cfg_freq", "season_length": "cfg_season", "transform": "cfg_transform",
    "horizon": "cfg_horizon", "n_windows": "cfg_windows", "step_size": "cfg_step",
    "stats_models": "cfg_stats", "ml_models": "cfg_ml", "neural_models": "cfg_neural",
    "ml_lags": "cfg_lags", "ml_difference": "cfg_diff",
    "nn_input_size": "cfg_input_size", "nn_max_steps": "cfg_max_steps",
    "rank_metric": "cfg_rank", "top_k": "cfg_top_k",
}

FREQ_CHOICES = {
    "h": "Hourly (h)", "D": "Daily (D)", "B": "Business days (B)",
    "W-SUN": "Weekly, Sundays (W-SUN)", "W-MON": "Weekly, Mondays (W-MON)",
    "MS": "Monthly, start (MS)", "ME": "Monthly, end (ME)",
    "QS": "Quarterly, start (QS)", "QE": "Quarterly, end (QE)",
    "YS": "Yearly, start (YS)", "YE": "Yearly, end (YE)",
}
# Categorical slots 1-8 of the validated default palette (dataviz skill): fixed order, never cycled.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ACTUAL_COLOR = "#3d3d3d"


def apply_config(cfg: BacktestConfig):
    """Write a loaded configuration into the widgets' session state (before they are drawn)."""
    for name, key in CFG_KEYS.items():
        value = getattr(cfg, name)
        if name == "ml_lags":
            value = ", ".join(map(str, value))
        if value is None:
            st.session_state.pop(key, None)
        else:
            st.session_state[key] = value
    # The data the configuration names will look "new"; keep the loaded values instead of
    # resetting them to that dataset's defaults.
    st.session_state["_skip_reset"] = True
    st.session_state.pop("_data_sig", None)
    st.session_state.pop("backtest", None)


def config_loader():
    """Top of the sidebar: load a saved JSON configuration. Returns a slot for the save button,
    filled at the end of the sidebar once every setting is known."""
    box = st.sidebar.expander("Save / load configuration")
    uploaded = box.file_uploader("Load a configuration (.json)", type=["json"], key="cfg_upload")
    if uploaded is not None and st.session_state.get("_cfg_applied") != uploaded.file_id:
        st.session_state["_cfg_applied"] = uploaded.file_id
        try:
            cfg, notes = BacktestConfig.from_json(uploaded.getvalue().decode("utf-8-sig"))
        except (ValueError, UnicodeDecodeError) as e:
            st.session_state["_cfg_msg"] = ("error", f"Could not load {uploaded.name}: {e}", [])
        else:
            apply_config(cfg)
            st.session_state["_cfg_msg"] = ("success", f"Loaded {uploaded.name}", notes)
        st.rerun()
    if "_cfg_msg" in st.session_state:
        kind, text, notes = st.session_state["_cfg_msg"]
        getattr(box, kind)(text)
        for note in notes:
            box.warning(note)
    return box.container()


def set_defaults_for_new_data(signature: str, prepared: PreparedSeries, metadata: dict):
    """When the data changes, reset the settings to ones that suit it (unless a configuration was
    just loaded), shrinking the horizon if the series is too short for the usual one."""
    first_run = "cfg_freq" not in st.session_state
    if st.session_state.get("_data_sig") == signature and not first_run:
        return
    st.session_state["_data_sig"] = signature
    st.session_state.pop("backtest", None)
    if st.session_state.pop("_skip_reset", False) and not first_run:
        return
    freq = prepared.freq or metadata.get("freq") or "MS"
    m_default, h_default = freq_defaults(freq)
    m = int(metadata.get("season_length", m_default))
    h = int(metadata.get("recommended_horizon", h_default))
    cfg = BacktestConfig(freq=freq, season_length=m, horizon=h, n_windows=3, step_size=h,
                         ml_lags=sorted({1, m}) if m > 1 else [1, 2, 3],
                         nn_input_size=max(2 * m if m > 1 else 2 * h, 2 * h) if m <= 60 else 2 * h)
    if feasibility(len(prepared.df), cfg):           # too short: smaller input, then shorter horizon
        cfg.nn_input_size = max(cfg.horizon, 4)
    if feasibility(len(prepared.df), cfg):
        h_fit = largest_horizon(len(prepared.df), cfg)
        if h_fit:
            cfg.horizon = cfg.step_size = h_fit
    for name in ["freq", "season_length", "transform", "horizon", "n_windows", "step_size", "ml_lags",
                 "ml_difference", "nn_input_size", "nn_max_steps", "rank_metric", "top_k"]:
        value = getattr(cfg, name)
        st.session_state[CFG_KEYS[name]] = ", ".join(map(str, value)) if name == "ml_lags" else value
    for name in ["stats_models", "ml_models", "neural_models"]:
        st.session_state.setdefault(CFG_KEYS[name], list(getattr(cfg, name)))


def parse_lags(text: str) -> Tuple[List[int], Optional[str]]:
    try:
        lags = sorted({int(x) for x in str(text).replace(";", ",").split(",") if x.strip()})
    except ValueError:
        return [1], f"Lags must be whole numbers separated by commas ('{text}'). Using lag 1."
    if not lags or min(lags) < 1:
        return [1], "Lags must be positive whole numbers. Using lag 1."
    return lags, None


def freq_matches(ds: pd.Series, freq: str) -> bool:
    """True if the dates are exactly the regular calendar of freq (what Nixtla assumes)."""
    try:
        expected = pd.date_range(ds.iloc[0], periods=len(ds), freq=freq)
    except Exception:
        return False
    return expected.equals(pd.DatetimeIndex(ds))


def comparison_sidebar(prepared: PreparedSeries, save_slot) -> BacktestConfig:
    """Sections 2-5 of the sidebar in compare mode; returns the configuration they describe."""
    s = st.session_state
    st.sidebar.subheader("2. Series")
    options = list(FREQ_CHOICES)
    if prepared.freq and prepared.freq not in options:
        options.insert(0, prepared.freq)
    keep_valid("cfg_freq", options, prepared.freq or "MS")
    st.sidebar.selectbox(
        "Frequency:", options, key="cfg_freq",
        format_func=lambda f: FREQ_CHOICES.get(f, f"Detected ({f})") + (" (detected)" if f == prepared.freq else ""),
        help="The pandas frequency of the dates. It is detected from the data; it must match the dates.")
    st.sidebar.number_input("Season length:", min_value=1, max_value=400, step=1, key="cfg_season",
                            help="Periods per season: 12 for monthly data with a yearly cycle, 7 for daily data with a weekly one. Also the m of MASE.")

    keep_valid("cfg_transform", list(TRANSFORMS), "none")
    st.sidebar.selectbox(
        "Transform the data:", list(TRANSFORMS), key="cfg_transform", format_func=TRANSFORMS.get,
        help="The models are trained on the transformed values; every forecast is transformed back before it "
             "is scored and plotted, so the metrics stay in your data's units. " + " ".join(
                 TRANSFORM_HELP[t] for t in TRANSFORMS if t != "none"))

    st.sidebar.subheader("3. Back-test windows")
    n = len(prepared.df)
    st.sidebar.number_input("Forecast horizon (h):", min_value=1, max_value=max(1, n - 1), step=1, key="cfg_horizon",
                            help="Periods forecast from each cutoff.")
    st.sidebar.number_input("Number of windows:", min_value=1, max_value=20, step=1, key="cfg_windows",
                            help="How many cutoffs to back-test from. Metrics are averaged over them.")
    st.sidebar.number_input("Step between windows:", min_value=1, max_value=max(1, n - 1), step=1, key="cfg_step",
                            help="Periods between consecutive cutoffs. Equal to h: windows side by side, no overlap.")

    st.sidebar.subheader("4. Models")
    st.sidebar.multiselect("StatsForecast:", STATS_MODELS, key="cfg_stats")
    st.sidebar.multiselect("MLForecast:", ML_MODELS, key="cfg_ml")
    st.sidebar.multiselect("NeuralForecast:", NEURAL_MODELS, key="cfg_neural")
    with st.sidebar.expander("Model settings"):
        st.text_input("ML lags (comma-separated):", key="cfg_lags",
                      help="Past values used as features, e.g. 1, 12 = last period and same period last year.")
        st.checkbox("Difference the target for ML models", key="cfg_diff",
                    help="Trees cannot extrapolate a trend; forecasting the change (y_t - y_t-1) fixes that.")
        st.number_input("Neural input size (lookback):", min_value=2, max_value=max(2, n), step=1, key="cfg_input_size")
        st.number_input("Neural max training steps:", min_value=10, max_value=2000, step=10, key="cfg_max_steps",
                        help="More steps fit better but take longer. 200 takes seconds on a CPU.")

    st.sidebar.subheader("5. Leaderboard")
    st.sidebar.selectbox("Rank by:", METRICS, key="cfg_rank", help="Lower is better for every metric.")
    st.sidebar.slider("Models in the combined plot:", min_value=2, max_value=5, key="cfg_top_k")

    lags, lag_problem = parse_lags(s["cfg_lags"])
    if lag_problem:
        st.sidebar.error(lag_problem)
    cfg = BacktestConfig(
        data_source=s["cfg_data_source"], dataset_name=s.get("cfg_dataset"),
        csv_name=s.get("cfg_csv_name") if s["cfg_data_source"] == "Upload CSV" else None,
        date_col=s.get("cfg_date_col") if s["cfg_data_source"] == "Upload CSV" else "ds",
        value_col=s.get("cfg_value_col") if s["cfg_data_source"] == "Upload CSV" else "y",
        freq=s["cfg_freq"], season_length=int(s["cfg_season"]), transform=s.get("cfg_transform", "none"),
        horizon=int(s["cfg_horizon"]), n_windows=int(s["cfg_windows"]), step_size=int(s["cfg_step"]),
        stats_models=list(s["cfg_stats"]), ml_models=list(s["cfg_ml"]), neural_models=list(s["cfg_neural"]),
        ml_lags=lags, ml_difference=bool(s["cfg_diff"]),
        nn_input_size=int(s["cfg_input_size"]), nn_max_steps=int(s["cfg_max_steps"]),
        rank_metric=s["cfg_rank"], top_k=int(s["cfg_top_k"]),
    )
    if cfg.data_source == "Sample Dataset":
        cfg.dataset_name = s.get("cfg_dataset")
    save_slot.download_button(
        "Save this configuration (.json)", data=cfg.to_json(),
        file_name="forecast_config.json", mime="application/json", width="stretch",
        help="Data source, columns, frequency, windows, models and their settings. Load it again above.")
    return cfg


def backtest_plan(data: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    """The cutoffs and test periods the back-test will use (assuming it is feasible)."""
    n, rows = len(data), []
    for w in range(cfg.n_windows):
        end = n - cfg.step_size * (cfg.n_windows - 1 - w)      # one past the window's last row
        start = end - cfg.horizon
        rows.append({"Window": w + 1, "Train on": f"{data['ds'].iloc[0].date()} … {data['ds'].iloc[start - 1].date()}",
                     "Training rows": start,
                     "Forecast": f"{data['ds'].iloc[start].date()} … {data['ds'].iloc[end - 1].date()}"})
    return pd.DataFrame(rows)


def model_colors(cfg: BacktestConfig, top: List[str]) -> Dict[str, str]:
    """Color follows the model, not its rank: slots follow the selection order when it fits
    the eight slots, else the plotted models' order."""
    order = cfg.all_models if len(cfg.all_models) <= len(SERIES_COLORS) else top
    return {m: SERIES_COLORS[order.index(m)] for m in top}


def plot_top_models(data: pd.DataFrame, cv: pd.DataFrame, top: List[str], colors: Dict[str, str],
                    cfg: BacktestConfig, names: Optional[Dict[str, str]] = None) -> go.Figure:
    """The actual series with every back-test window's forecasts of the top models."""
    cutoffs = sorted(cv["cutoff"].unique())
    first = data.index[data["ds"] == cutoffs[0]][0]
    context = max(2 * cfg.horizon, 2 * cfg.season_length, 24)
    shown = data.iloc[max(0, first - context):]

    fig = go.Figure()
    for i, cutoff in enumerate(cutoffs):
        window = cv[cv["cutoff"] == cutoff]
        fig.add_vrect(x0=cutoff, x1=window["ds"].max(), fillcolor="#8c8c8c", opacity=0.08, line_width=0)
        fig.add_vline(x=cutoff, line=dict(color="#8c8c8c", width=1, dash="dot"))
        fig.add_annotation(x=cutoff, y=1.0, yref="paper", text=f"W{i + 1}", showarrow=False,
                           xanchor="left", yanchor="bottom", font=dict(size=11, color="#6b6b6b"))
    fig.add_trace(go.Scatter(x=shown["ds"], y=shown["y"], mode="lines", name="Actual",
                             line=dict(color=ACTUAL_COLOR, width=2)))
    for rank, model in enumerate(top, start=1):
        xs, ys = [], []
        for cutoff in cutoffs:                      # one segment per window, broken between windows
            window = cv[cv["cutoff"] == cutoff]
            xs += list(window["ds"]) + [None]
            ys += list(window[model]) + [None]
        label = (names or {}).get(model, model)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=f"#{rank} {label}",
                                 line=dict(color=colors[model], width=2),
                                 hovertemplate=f"{label}: %{{y:.2f}}<extra></extra>"))
    fig.update_layout(template="plotly_white", height=500, hovermode="x unified",
                      xaxis_title="Date", yaxis_title="Value",
                      legend=dict(orientation="h", yanchor="bottom", y=1.06, x=0),
                      margin=dict(t=70))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#ececec")
    return fig


def plot_metric_by_window(per_window: pd.DataFrame, top: List[str], colors: Dict[str, str],
                          metric: str) -> go.Figure:
    rows = per_window[per_window["metric"] == metric].sort_values("cutoff")
    labels = [f"W{i + 1} ({pd.Timestamp(c).date()})" for i, c in enumerate(rows["cutoff"])]
    fig = go.Figure()
    for rank, model in enumerate(top, start=1):
        fig.add_trace(go.Bar(x=labels, y=rows[model], name=f"#{rank} {model}",
                             marker=dict(color=colors[model], line=dict(color="white", width=2)),
                             hovertemplate=f"{model}<br>%{{x}}: %{{y:.3f}}<extra></extra>"))
    fig.update_layout(template="plotly_white", height=320, barmode="group", bargap=0.3,
                      yaxis_title=metric + (" (%)" if metric == "sMAPE" else ""),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), margin=dict(t=40))
    fig.update_yaxes(gridcolor="#ececec")
    return fig


def comparison_page(prepared: PreparedSeries, metadata: dict, signature: str, save_slot):
    data = prepared.df
    set_defaults_for_new_data(signature, prepared, metadata)
    cfg = comparison_sidebar(prepared, save_slot)
    show_data_overview(data[["ds", "y"]], prepared.warnings)

    st.header("Back-test plan")
    problems = feasibility(len(data), cfg)
    bad_transform = transform_problem(data["y"], cfg.transform)
    if bad_transform:
        problems.append(bad_transform)
    if not freq_matches(data["ds"], cfg.freq):
        problems.append(f"The dates do not follow the '{cfg.freq}' frequency"
                        + (f"; the data looks like '{prepared.freq}'." if prepared.freq else ".")
                        + " Pick the matching frequency in the sidebar.")
    lib_count = {"StatsForecast": len(cfg.stats_models), "MLForecast": len(cfg.ml_models),
                 "NeuralForecast": len(cfg.neural_models)}
    st.write(f"**{len(cfg.all_models)} models** — " + ", ".join(f"{k}: {v}" for k, v in lib_count.items())
             + f" · {cfg.n_windows} window(s) of h = {cfg.horizon}, step {cfg.step_size}"
             + f" · {test_length(cfg)} of {len(data)} rows held out")
    if len(cfg.all_models) < 4 or min(lib_count.values()) == 0:
        st.info("Tip: a fair comparison uses at least 4 models with one from each library "
                "(e.g. AutoARIMA + AutoETS + SeasonalNaive, LightGBM, NHITS).")
    if cfg.season_length > 52 and {"AutoARIMA", "AutoTheta"} & set(cfg.stats_models):
        st.warning(f"Season length {cfg.season_length} makes AutoARIMA/AutoTheta slow (a minute or more per window).")
    for w in slow_run_warnings(len(data), cfg):
        st.warning(f"**This run may be slow.** {w}")
    if problems:
        for p in problems:
            st.error(f"{p}")
    else:
        st.dataframe(backtest_plan(data, cfg), hide_index=True, width="stretch")
        if cfg.transform != "none":
            with st.expander(f"Transform: {TRANSFORMS[cfg.transform]}. See the series the models are trained on"):
                st.caption(TRANSFORM_HELP[cfg.transform] + " Forecasts are transformed back before scoring, so the "
                           "leaderboard and the plots are in your data's units.")
                shown = data[["ds"]].assign(y=apply_transform(data["y"].astype(float), cfg.transform))
                st.plotly_chart(plot_time_series(shown, title=f"{TRANSFORMS[cfg.transform]} of the series"),
                                width="stretch")

    if st.button("Run back-test", type="primary", width="stretch", disabled=bool(problems)):
        bar = st.progress(0.0, text="Starting…")
        result = run_backtest(data, cfg, progress=lambda p: bar.progress(p.fraction, text=expert_progress(p)))
        per_window = evaluate_backtest(result, data, cfg.season_length) if result.family else pd.DataFrame()
        bar.empty()
        st.session_state["backtest"] = {"cfg": cfg, "result": result, "per_window": per_window,
                                        "run_id": uuid.uuid4().hex}

    run = st.session_state.get("backtest")
    if run is None:
        return
    result, per_window, run_cfg = run["result"], run["per_window"], run["cfg"]
    for lib, err in result.errors.items():
        st.warning(f"**{lib} failed** and is left out of the leaderboard: {err}")
    if per_window.empty:
        st.error("No model produced forecasts, so there is nothing to rank. See the messages above.")
        return

    ignore = ("rank_metric", "top_k")
    changed = [f for f in CFG_KEYS if f not in ignore and getattr(run_cfg, f) != getattr(cfg, f)]
    if changed:
        st.info("The settings changed since this run (" + ", ".join(changed) + "). Press **Run back-test** to update.")

    st.header("Leaderboard")
    st.caption(f"Each metric is averaged over {run_cfg.n_windows} back-test window(s) of h = {run_cfg.horizon}. "
               f"Ranked by **{cfg.rank_metric}** (lower is better); the best value in each column is bold. "
               "Times: " + ", ".join(f"{k} {v:.1f}s" for k, v in result.seconds.items()))
    board = leaderboard(per_window, result.family, cfg.rank_metric)
    top = board["Model"].head(cfg.top_k).tolist()
    colors = model_colors(run_cfg, top)

    for col, (_, row) in zip(st.columns(len(top)), board.head(len(top)).iterrows()):
        unit = "%" if cfg.rank_metric == "sMAPE" else ""
        col.metric(f"#{int(row['Rank'])} {row['Model']}",
                   f"{row[cfg.rank_metric]:.3f}{unit}", help=f"{row['Library']} · {cfg.rank_metric} averaged over the windows")

    styled = (board.style
              .format({m: "{:.3f}" for m in METRICS + [f"{cfg.rank_metric} std"]} | {"sMAPE": "{:.2f}%"}, na_rep="—")
              .highlight_min(subset=METRICS, props="font-weight: 700; background-color: rgba(37,125,224,0.12)"))
    st.dataframe(styled, hide_index=True, width="stretch",
                 column_config={m: st.column_config.Column(help=METRIC_HELP[m]) for m in METRICS}
                 | {"Windows won": st.column_config.Column(help=f"Windows in which the model had the lowest {cfg.rank_metric}."),
                    f"{cfg.rank_metric} std": st.column_config.Column(help="Spread across windows: lower = more consistent.")})
    with st.expander("What the metrics mean"):
        for m in METRICS:
            st.markdown(f"- **{m}**: {METRIC_HELP[m]}")
        st.markdown("- **Windows won**: in how many windows the model had the best score on the ranking metric.")

    st.header(f"Top {len(top)} models over the back-test windows")
    st.plotly_chart(plot_top_models(data, result.cv, top, colors, run_cfg), width="stretch")
    st.caption("Shaded: the back-test windows (W1, W2, …); each model's line is its forecast from that window's cutoff.")
    st.subheader(f"{cfg.rank_metric} in each window")
    st.plotly_chart(plot_metric_by_window(per_window, top, colors, cfg.rank_metric), width="stretch")

    future_section(data, run, board)
    explain_panel(data, run_cfg, board, per_window, result, cfg.rank_metric, run["run_id"], AUDIENCE_STUDENT)

    with st.expander("Per-window metrics (all models)"):
        table = per_window.copy()
        table["cutoff"] = pd.to_datetime(table["cutoff"]).dt.date
        st.dataframe(table.round(4), hide_index=True, width="stretch")
    with st.expander("Back-test forecasts (all models)"):
        st.dataframe(result.cv, hide_index=True, width="stretch")
    with st.expander("How each library is back-tested"):
        st.markdown("""
- **StatsForecast** `cross_validation(h, n_windows, step_size)`: refit at every cutoff; forecasts the
  horizon recursively, as these models do.
- **MLForecast** `cross_validation(n_windows, h, step_size, refit=True)`: one model per window on the lags,
  fed its own forecasts across the horizon (recursive).
- **NeuralForecast** `cross_validation(n_windows, step_size)`: each network outputs the whole horizon at once
  (direct). Trained once on the data before the first window, then slid over the windows with the real history.
- The forecasts are merged on `unique_id, ds, cutoff, y` and scored per window with `utilsforecast.evaluate`;
  MASE is scaled by the seasonal-naive error of the data up to each cutoff.
""")

    st.subheader("Download")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Leaderboard CSV", board.to_csv(index=False), "leaderboard.csv", "text/csv", width="stretch")
    d2.download_button("Back-test forecasts CSV", result.cv.to_csv(index=False), "backtest_forecasts.csv", "text/csv", width="stretch")
    d3.download_button("Per-window metrics CSV", per_window.to_csv(index=False), "backtest_metrics.csv", "text/csv", width="stretch")


# ======================================================================================
# "Explain the results" (explain.py)
# ======================================================================================
MAX_EXPLANATIONS_PER_SESSION = 10   # the app is public and every explanation is billed to the key


def anthropic_api_key() -> Optional[str]:
    """ANTHROPIC_API_KEY from Streamlit secrets (.streamlit/secrets.toml locally, the app's Secrets on
    Streamlit Cloud), else from the environment."""
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:  # no secrets file at all
        key = None
    return key or os.environ.get("ANTHROPIC_API_KEY")


def explain_panel(data: pd.DataFrame, run_cfg: BacktestConfig, board: pd.DataFrame, per_window: pd.DataFrame,
                  result, rank_metric: str, run_id: str, audience: str, auto: bool = False,
                  plain_names: Optional[Dict[str, str]] = None, future: Optional[pd.DataFrame] = None,
                  future_model: Optional[str] = None, heading: str = "Explain the results"):
    """Claude's narrative of the run, for the audience chosen at the top of the sidebar. With auto=True
    (simple mode) it is written as soon as the results appear; otherwise on a button press."""
    st.header(heading)
    api_key = anthropic_api_key()
    if not api_key:
        st.info("AI explanations are off: no `ANTHROPIC_API_KEY` was found. Add it to `.streamlit/secrets.toml` "
                "(locally) or to the app's **Settings → Secrets** on Streamlit Cloud.")
        return

    series_label = (run_cfg.dataset_name if run_cfg.data_source == "Sample Dataset"
                    else f"{run_cfg.csv_name} (column '{run_cfg.value_col}')")
    brief = build_brief(series_label, data, run_cfg, board, per_window, result.errors, rank_metric,
                        plain_names=plain_names, future=future, future_model=future_model)
    cache = st.session_state.setdefault("explanations", {})
    failed = st.session_state.setdefault("explanations_failed", set())
    key = (run_id, rank_metric, audience)
    used = st.session_state.get("explanations_used", 0)
    at_cap = used >= MAX_EXPLANATIONS_PER_SESSION

    if key in cache:
        with st.container(border=True):
            st.markdown(cache[key])
        st.caption(f"Written by Claude ({EXPLAIN_MODEL}) from the results and summary statistics; the data itself "
                   "is not sent. AI can make mistakes: check the figures against the results above.")

    label = "Rewrite the explanation" if key in cache else "Explain these results"
    clicked = st.button(label, type="secondary" if key in cache else "primary", disabled=at_cap, key=f"explain_{audience}")
    if at_cap:
        st.caption(f"The limit of {MAX_EXPLANATIONS_PER_SESSION} explanations per session is reached. Reload the page to start a new session.")

    if clicked or (auto and key not in cache and key not in failed and not at_cap):
        st.session_state["explanations_used"] = used + 1
        with st.container(border=True):
            try:
                with st.spinner("Claude is reading the results…"):
                    stream = stream_explanation(api_key, brief, audience)
                    first = next(stream, "")       # wait for the first words inside the spinner
                text = st.write_stream(_prepend(first, stream))
            except ExplanationError as e:
                failed.add(key)                    # no automatic retry loop; the button retries
                st.error(f"{e}")
                return
        failed.discard(key)
        cache[key] = text if isinstance(text, str) else "".join(map(str, text))
        st.rerun()  # redraw from the cache, with the button now reading "Rewrite"
    with st.expander("What is sent to Claude"):
        st.code(brief, language="markdown")


def _prepend(first: str, rest):
    if first:
        yield first
    yield from rest


# ======================================================================================
# Forecasting ahead with one model (both modes)
# ======================================================================================
def plot_future(data: pd.DataFrame, future: pd.DataFrame, label: str, unit: str) -> go.Figure:
    """Recent history, the forecast and its likely range. One forecast line, so it wears the theme color."""
    color = active_theme().primary
    shown = data.iloc[-max(3 * len(future), 36):]
    last = shown.iloc[-1]
    fig = go.Figure()
    if "low" in future:
        fig.add_trace(go.Scatter(x=list(future["ds"]) + list(future["ds"][::-1]),
                                 y=list(future["high"]) + list(future["low"][::-1]),
                                 fill="toself", fillcolor=rgba(color, 0.16), line=dict(width=0),
                                 name="Likely range (80%)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=shown["ds"], y=shown["y"], mode="lines", name="Actual",
                             line=dict(color=ACTUAL_COLOR, width=2)))
    fig.add_trace(go.Scatter(x=[last["ds"], *future["ds"]], y=[last["y"], *future["forecast"]],
                             mode="lines", name=f"Forecast ({label})", line=dict(color=color, width=2.5),
                             hovertemplate="Forecast: %{y:.2f}<extra></extra>"))
    fig.add_vline(x=last["ds"], line=dict(color="#8c8c8c", width=1, dash="dot"))
    fig.update_layout(template="plotly_white", height=460, hovermode="x unified", xaxis_title="Date",
                      yaxis_title="Value", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      margin=dict(t=40))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#ececec")
    return fig


def future_table(future: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"Date": future["ds"].dt.date, "Forecast": future["forecast"].round(2)})
    if "low" in future:
        out["Likely low"] = future["low"].round(2)
        out["Likely high"] = future["high"].round(2)
    return out


def future_section(data: pd.DataFrame, run: dict, board: pd.DataFrame):
    """Expert mode: forecast past the end of the data with any model from the leaderboard."""
    run_cfg, result = run["cfg"], run["result"]
    st.header("Forecast ahead")
    models = board["Model"].tolist()
    keep_valid("future_model", models, models[0])
    rank = dict(zip(board["Model"], board["Rank"]))
    model = st.selectbox(f"Fit on all {len(data)} rows and forecast the next {run_cfg.horizon} periods with:",
                         models, key="future_model", format_func=lambda m: f"#{rank[m]} {m}")
    cache = st.session_state.setdefault("futures", {})
    key = (run["run_id"], model)
    if st.button(f"Forecast with {model}", key="future_go"):
        try:
            with st.spinner(f"Fitting {model} on the whole series…"):
                cache[key] = forecast_future(data, run_cfg, model, result.family[model], cv=result.cv)
        except Exception as e:
            st.error(f"{model} could not forecast: {type(e).__name__}: {e}")
    if key in cache:
        future = cache[key]
        st.plotly_chart(plot_future(data, future, model, freq_unit(run_cfg.freq)), width="stretch")
        st.caption("Likely range: the forecast ± the size of miss this model stayed within 80% of the time in "
                   "the back-test windows. It is a rough guide and does not widen further ahead.")
        with st.expander("Forecast table"):
            st.dataframe(future_table(future), hide_index=True, width="stretch")
        st.download_button("Forecast CSV", future_table(future).to_csv(index=False), f"forecast_{model}.csv", "text/csv")


# ======================================================================================
# Simple mode: for people new to forecasting (simple_mode.py)
# ======================================================================================
LEVEL_SIMPLE = "I'm new to forecasting"
LEVEL_EXPERT = "I know forecasting"

def expert_progress(p: Progress) -> str:
    if p.library == "Scoring":
        return "Scoring the forecasts…"
    return (f"Running {p.library}: {p.model} (model {p.number} of {p.total})"
            + (f", {p.detail}" if p.detail else "") + "…")


def simple_progress(p: Progress, m: int) -> str:
    if p.library == "Scoring":
        return "Comparing the methods…"
    return (f"Testing method {p.number} of {p.total}: {plain_name(p.model, m)}"
            + (f", {p.detail}" if p.detail else "") + "…")


def simple_duration(n_rows: int, cfg: BacktestConfig) -> str:
    """The run-time sentence for Simple mode: about a minute, unless ARIMA on a long history makes it longer."""
    if slow_run_warnings(n_rows, cfg, extra_fits=1):
        minutes = autoarima_minutes(n_rows) * (cfg.n_windows + 1)
        return (f"**Your data is long ({n_rows:,} rows), so this may take about {minutes:.0f} minutes or more**, "
                "mostly for one method (ARIMA). The progress bar shows which method it is on.")
    return "This takes about a minute."


def simple_sidebar(prepared: PreparedSeries, metadata: dict, signature: str) -> int:
    """Section 2 in simple mode: only how far ahead to forecast."""
    n, freq = len(prepared.df), prepared.freq
    top = max_simple_horizon(n)
    if st.session_state.get("_simple_sig") != signature or "simple_horizon" not in st.session_state:
        st.session_state["_simple_sig"] = signature
        default = int(metadata.get("recommended_horizon", freq_defaults(freq)[1]))
        st.session_state["simple_horizon"] = max(1, min(default, top))
    st.session_state["simple_horizon"] = max(1, min(int(st.session_state["simple_horizon"]), top))
    st.sidebar.subheader("2. How far ahead?")
    return int(st.sidebar.number_input(
        f"Forecast the next … {freq_unit(freq)}", min_value=1, max_value=top, step=1, key="simple_horizon",
        help=f"Up to {top} {freq_unit(freq, top)}: a third of your history, so the methods can be tested on the rest."))


def simple_page(prepared: PreparedSeries, metadata: dict, signature: str):
    data = prepared.df
    if prepared.freq is None:
        st.error("The dates are not evenly spaced (for example, some days or months are missing in an irregular "
                 "way), so the app cannot tell how often the data was recorded. Make sure there is one row per day, "
                 "week, month… and try again.")
        return
    horizon = simple_sidebar(prepared, metadata, signature)
    unit = freq_unit(prepared.freq, horizon)
    show_data_overview(data[["ds", "y"]], prepared.warnings, title="Your data")

    cfg, notes = auto_config(len(data), prepared.freq, horizon, metadata)
    if cfg is None:
        st.error(f"{notes[0]}")
        return
    cfg.data_source = st.session_state.get("cfg_data_source", "Sample Dataset")
    cfg.dataset_name = st.session_state.get("cfg_dataset") if cfg.data_source == "Sample Dataset" else None
    cfg.csv_name = st.session_state.get("cfg_csv_name") if cfg.data_source == "Upload CSV" else None
    cfg.value_col = st.session_state.get("cfg_value_col") if cfg.data_source == "Upload CSV" else "y"

    st.header("Forecast")
    st.markdown(f"The app will try **{len(cfg.all_models)} forecasting methods**, test each one on "
                f"{cfg.n_windows} past stretch{'es' if cfg.n_windows > 1 else ''} of {horizon} {unit} it has not seen, "
                f"keep the most accurate, and use it to forecast the next **{horizon} {unit}**. "
                + simple_duration(len(data), cfg))
    for note in notes:  # what the app adjusted for this data (shorter tests, a method left out, ...)
        st.caption(note)
    run = st.session_state.get("simple_run")
    if st.button("Make my forecast", type="primary", width="stretch"):
        bar = st.progress(0.0, text="Starting…")
        result = run_backtest(data, cfg, progress=lambda p: bar.progress(
            p.fraction, text=simple_progress(p, cfg.season_length)))
        if not result.family:
            bar.empty()
            st.error("None of the methods could forecast this data. Details: "
                     + "; ".join(f"{k}: {v}" for k, v in result.errors.items()))
            return
        per_window = evaluate_backtest(result, data, cfg.season_length)
        board = leaderboard(per_window, result.family, "MASE")
        best = board["Model"].iloc[0]
        bar.progress(1.0, text=f"Making your forecast with {plain_name(best, cfg.season_length)}…")
        try:
            future = forecast_future(data, cfg, best, result.family[best], cv=result.cv)
        except Exception as e:
            bar.empty()
            st.error(f"The best method could not make the final forecast ({type(e).__name__}: {e}).")
            return
        bar.empty()
        run = {"cfg": cfg, "result": result, "per_window": per_window, "board": board, "future": future,
               "notes": notes, "signature": signature, "horizon": horizon, "run_id": uuid.uuid4().hex}
        st.session_state["simple_run"] = run

    if run is None:
        return
    if run["signature"] != signature or run["horizon"] != horizon:
        st.info("Your data or the forecast length changed. Press **Make my forecast** to update the results.")
        return
    show_simple_results(data, run)


def show_simple_results(data: pd.DataFrame, run: dict):
    cfg, result, per_window, board, future = run["cfg"], run["result"], run["per_window"], run["board"], run["future"]
    m = cfg.season_length
    hl = headline(board, per_window, m)
    unit = freq_unit(cfg.freq, cfg.horizon)
    best_name = plain_name(hl.best, m)
    bench_name = plain_name("SeasonalNaive", m)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best method", best_name, help=plain_description(hl.best, m))
    c2.metric("Typical error", f"± {hl.typical_error:,.4g}", f"{hl.typical_error_pct:.1f}% of the actual value",
              delta_color="off", help="How far its forecasts were from what really happened, on average, in the tests.")
    if hl.vs_benchmark is not None:
        c3.metric(f"vs. “{bench_name}”", f"{abs(hl.vs_benchmark):.0%} {'better' if hl.vs_benchmark >= 0 else 'worse'}",
                  help=f"Compared with the simplest possible forecast: {plain_description('SeasonalNaive', m)}.")
    else:
        c3.metric("Simplest method won", "Yes", help="Repeating past values beat every model on this data.")
    c4.metric("Confidence", hl.confidence,
              help="How sure we are that this is the best method: " + hl.confidence_reason + ".")
    st.caption(f"Confidence is **{hl.confidence.lower()}** because {hl.confidence_reason}.")

    st.plotly_chart(plot_future(data, future, best_name, unit), width="stretch")
    st.caption(f"The shaded band is the likely range: in the tests, {best_name} was within this distance of the real "
               "value 8 times out of 10. It is a rough guide, and the further ahead, the less certain the forecast.")
    c1, c2 = st.columns([3, 1])
    with c1.expander("Forecast table"):
        st.dataframe(future_table(future), hide_index=True, width="stretch")
    c2.download_button("Download forecast (CSV)", future_table(future).to_csv(index=False), "forecast.csv",
                       "text/csv", width="stretch")

    names = {model: plain_name(model, m) for model in board["Model"]}
    explain_panel(data, cfg, board, per_window, result, "MASE", run["run_id"], AUDIENCE_PLAIN, auto=True,
                  plain_names=names, future=future, future_model=best_name, heading="What this means")

    with st.expander("How the app picked this method"):
        st.markdown(f"Each method forecast {cfg.n_windows} past stretch{'es' if cfg.n_windows > 1 else ''} of "
                    f"{cfg.horizon} {unit} without seeing them; the most accurate on average was kept.")
        st.dataframe(plain_ranking(board, m), hide_index=True, width="stretch")
        top = board["Model"].head(3).tolist()
        st.plotly_chart(plot_top_models(data, result.cv, top, model_colors(cfg, top), cfg, names=names),
                        width="stretch")
        st.caption("Shaded: the past stretches the methods were tested on; each line is a method's forecast of it.")
        for lib, err in result.errors.items():
            st.caption(f"One group of methods ({lib}) could not run on this data and was skipped.")
    st.caption("Want to choose the methods and test settings yourself? Switch to **I know forecasting** at the "
               "top of the sidebar.")


def show_getting_started_simple():
    st.info("Choose your data in the sidebar to get started.")
    st.markdown("""
### How it works

1. **Your data:** upload a spreadsheet saved as CSV with one column of **dates** and one column of **numbers**
   (sales, visitors, energy use…), or try an example.
2. **How far ahead:** choose how many days, weeks or months to forecast.
3. **Make my forecast:** the app tries several forecasting methods, tests each one on your own past data,
   keeps the most accurate and explains the result in plain words.

Your file should look like this:

| date       | sales |
|------------|-------|
| 2024-01-01 | 1200  |
| 2024-02-01 | 1350  |
| 2024-03-01 | 1280  |
""")


# ======================================================================================
# Main
# ======================================================================================
MODE_COMPARE = "Compare models (back-test)"
MODE_SINGLE = "Single model"


def active_theme() -> Theme:
    """The theme of the data chosen in the sidebar. Widget values are in session_state before the script
    reruns, so the right theme is known before the sidebar is drawn."""
    first = next(iter(DATASETS)) if SAMPLE_DATA_AVAILABLE else None
    has_file = st.session_state.get("csv_upload") is not None  # the look applies only while a file is loaded
    return theme_for(st.session_state.get("cfg_data_source", "Sample Dataset"),
                     st.session_state.get("cfg_dataset", first),
                     st.session_state.get("upload_look") if has_file else None)


def upload_look_picker():
    """Shown under the file box once a file is uploaded. Streamlit forgets a widget's value while it is
    hidden, so the choice is kept in upload_look and the widget is refilled from it each time."""
    st.session_state.setdefault("upload_look", "Plain")
    st.session_state["upload_look_widget"] = st.session_state["upload_look"]
    st.sidebar.selectbox("Choose a look", list(UPLOAD_LOOKS), key="upload_look_widget",
                         on_change=lambda: st.session_state.update(upload_look=st.session_state["upload_look_widget"]),
                         help="Changes only the app's colors and picture, not the forecast.")


def apply_theme() -> Theme:
    """Recolor the page for the chosen data and put its badge at the top of the sidebar."""
    theme = active_theme()
    st.html(theme_css(theme))
    st.logo(logo_svg(theme), size="large")
    return theme


def rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def main():
    """Main Streamlit app"""
    initialize_session_state()
    theme = apply_theme()

    st.sidebar.header("Configuration")
    level = st.sidebar.radio(
        "Who is using the app?", [LEVEL_SIMPLE, LEVEL_EXPERT], key="user_level",
        help="New to forecasting: the app picks the best method for you and explains everything in plain words. "
             "Know forecasting: choose the models, back-test windows and metrics yourself.")
    if level == LEVEL_SIMPLE:
        st.html(banner_html(theme, "Forecast your data",
                            "Upload your numbers (sales, visitors, energy use…) and get a forecast. The app tests "
                            "several forecasting methods on your own past data, keeps the most accurate one, and "
                            "explains what it found."))
        loaded = sidebar_data(simple=True)
        if loaded is None:
            show_getting_started_simple()
            return
        simple_page(*loaded)
        return

    st.html(banner_html(theme, "Time Series Forecasting App",
                        "Compare statistical, machine-learning and deep-learning models on your data."))
    st.markdown("""
    This app supports three forecasting paradigms using Nixtla's ecosystem:
    - **StatsForecast**: Statistical models (ARIMA, ETS, etc.)
    - **MLForecast**: Machine learning models (XGBoost, LightGBM, etc.)
    - **NeuralForecast**: Deep learning models (LSTM, NHITS, etc.)

    **Compare models** back-tests several models from all three libraries over rolling windows and ranks them;
    **Single model** runs one model at one horizon.
    """)

    mode = st.sidebar.radio("Mode:", [MODE_COMPARE, MODE_SINGLE], key="app_mode")
    save_slot = config_loader() if mode == MODE_COMPARE else None

    loaded = sidebar_data()
    if loaded is None:
        show_getting_started()
        return
    prepared, metadata, signature = loaded

    if mode == MODE_COMPARE:
        comparison_page(prepared, metadata, signature, save_slot)
    else:
        if not STATSFORECAST_AVAILABLE:
            st.error("The single-model page needs the StatsForecast module.")
            return
        single_model_page(prepared.df[["ds", "y"]], metadata, prepared.warnings)


# ======================================================================================
# Mode 2: one model, one strategy (the original app)
# ======================================================================================
def single_model_page(data: pd.DataFrame, metadata: dict, data_notes: List[str]):
    if data_notes:
        with st.expander(f"{len(data_notes)} data check note(s): what was cleaned"):
            for note in data_notes:
                st.write(f"- {note}")
    # Module Selection
    st.sidebar.subheader("2. Forecasting Module")
    available_modules = []
    if STATSFORECAST_AVAILABLE:
        available_modules.append("StatsForecast")
    if MLFORECAST_AVAILABLE:
        available_modules.append("MLForecast")
    if NEURALFORECAST_AVAILABLE:
        available_modules.append("NeuralForecast")

    if not available_modules:
        st.error("No forecasting modules available. Please install required packages.")
        return

    module_type = st.sidebar.radio(
        "Select module:",
        options=available_modules,
        help="StatsForecast=Statistical, MLForecast=ML, NeuralForecast=DL"
    )

    # Model Selection
    st.sidebar.subheader("3. Model Selection")
    if module_type == "StatsForecast":
        model_type = st.sidebar.selectbox("Select model:", STATSFORECAST_MODELS)
    elif module_type == "MLForecast":
        model_type = st.sidebar.selectbox("Select model:", MLFORECAST_MODELS)
    else:  # NeuralForecast
        model_type = st.sidebar.selectbox("Select model:", NEURALFORECAST_MODELS)

    # Strategy Selection
    st.sidebar.subheader("4. Forecasting Strategy")
    strategy = st.sidebar.radio(
        "Select strategy:",
        [
            "One-step forecast",
            "Multi-step recursive",
            "Multi-output direct"
        ],
        help="One-step: each test period forecast from the real data before it (cross_validation, h=1). Recursive: one-step model fed its own forecasts. Direct: the whole horizon at once (multi-output)."
    )

    # Show warning for StatsForecast + Multi-output
    if module_type == "StatsForecast" and strategy == "Multi-output direct":
        st.sidebar.warning("Multi-output is NOT supported for StatsForecast models")

    # Parameters
    st.sidebar.subheader("5. Parameters")

    # Train/Test Split
    test_size = st.sidebar.slider(
        "Test set size (%)",
        min_value=5,
        max_value=50,
        value=20,
        step=5,
        help="Percentage of data to use for testing"
    )

    test_size_n = int(len(data) * test_size / 100)
    if test_size_n < 1 or len(data) - test_size_n < 5:
        st.error(f"{len(data)} rows are too few for a {test_size}% test set: it needs at least 1 test row "
                 "and 5 training rows. Change the test size or use a longer series.")
        return
    train_df, test_df = train_test_split_ts(data, test_size=test_size_n)

    st.sidebar.info(f"Train: {len(train_df)} | Test: {len(test_df)}")

    # Frequency
    if metadata and 'freq' in metadata:
        default_freq = metadata['freq']
    else:
        default_freq = 'MS'

    # Find the index of default frequency
    freq_values = list(FREQUENCY_OPTIONS.values())
    try:
        freq_index = freq_values.index(default_freq)
    except ValueError:
        freq_index = 3  # Default to Monthly Start

    freq_label = st.sidebar.selectbox(
        "Frequency:",
        options=list(FREQUENCY_OPTIONS.keys()),
        index=freq_index,
        help="Time series frequency"
    )
    freq = FREQUENCY_OPTIONS[freq_label]

    # Season length
    if metadata and 'season_length' in metadata:
        default_season = metadata['season_length']
    else:
        default_season = 12

    season_length = st.sidebar.number_input(
        "Season length:",
        min_value=1,
        max_value=365,
        value=default_season,
        help="Number of periods in a season (e.g., 12 for monthly data with yearly seasonality)"
    )

    # Forecast horizon
    if metadata and 'recommended_horizon' in metadata:
        default_horizon = metadata['recommended_horizon']
    else:
        default_horizon = min(12, len(test_df))

    horizon = st.sidebar.number_input(
        "Forecast horizon (h):",
        min_value=1,
        max_value=len(test_df),
        value=max(1, min(int(default_horizon), len(test_df))),  # never above the test set
        help="Number of periods to forecast ahead"
    )

    # Module-specific parameters
    model_params = {}

    if module_type == "MLForecast":
        with st.sidebar.expander("ML-Specific Parameters"):
            lags_input = st.text_input(
                "Lags (comma-separated):",
                value="1,12",
                help="Lag features to use (e.g., 1,12 for lag-1 and lag-12)"
            )
            try:
                lags = [int(x.strip()) for x in lags_input.split(',')]
            except ValueError:
                st.warning(f"Lags must be whole numbers separated by commas ('{lags_input}'). Using 1, 12.")
                lags = [1, 12]

    elif module_type == "NeuralForecast":
        with st.sidebar.expander("Neural-Specific Parameters"):
            input_size = st.number_input(
                "Input size (lookback window):",
                min_value=1,
                max_value=min(100, len(train_df)),
                value=min(12, len(train_df) // 2),
                help="Number of past observations to use"
            )

            hidden_size = st.number_input(
                "Hidden size:",
                min_value=4,
                max_value=128,
                value=16,
                help="Size of hidden layers"
            )

            max_steps = st.number_input(
                "Max training steps:",
                min_value=10,
                max_value=1000,
                value=100,
                help="Number of training epochs"
            )

            model_params = {
                'encoder_hidden_size': hidden_size,
                'max_steps': max_steps
            }

    # Prepare parameters dictionary
    params = {
        'freq': freq,
        'season_length': season_length,
        'horizon': horizon,
        'model_params': model_params
    }

    if module_type == "MLForecast":
        params['lags'] = lags

    if module_type == "NeuralForecast":
        params['input_size'] = input_size

    # Main area - Data Preview
    st.header("Data Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Data Summary")
        st.write(f"**Total observations:** {len(data)}")
        st.write(f"**Date range:** {data['ds'].min().date()} to {data['ds'].max().date()}")
        st.write(f"**Value range:** {data['y'].min():.2f} to {data['y'].max():.2f}")
        st.write(f"**Mean:** {data['y'].mean():.2f}")
        st.write(f"**Std Dev:** {data['y'].std():.2f}")

    with col2:
        st.subheader("Train/Test Split")
        st.write(f"**Training set:** {len(train_df)} observations")
        st.write(f"**Test set:** {len(test_df)} observations")
        st.write(f"**Split ratio:** {100-test_size}/{test_size}")

    # Plot time series
    st.subheader("Time Series Plot")
    fig = plot_time_series(data)
    st.plotly_chart(fig, width="stretch")

    # Show data table
    with st.expander("View Data Table"):
        col_left, col_right = st.columns(2)
        with col_left:
            st.write("**First 10 rows:**")
            st.dataframe(data.head(10))
        with col_right:
            st.write("**Last 10 rows:**")
            st.dataframe(data.tail(10))

    # Run Forecast Button
    st.header("Run Forecast")

    if st.button("Run Forecast", type="primary", width="stretch"):
        with st.spinner(f"Running {strategy} with {module_type} - {model_type}..."):
            results = run_forecast(
                module_type=module_type,
                model_type=model_type,
                strategy=strategy,
                train_df=train_df,
                test_df=test_df if strategy == "One-step forecast" else test_df,
                params=params
            )

            if results is not None:
                st.session_state.forecast_results = results
                st.success("Forecast completed successfully!")

    # Display Results
    if st.session_state.forecast_results is not None:
        results = st.session_state.forecast_results

        st.header("Forecast Results")

        # Metrics
        st.subheader("Performance Metrics")
        display_metrics(results['metrics'])

        # Forecast Plot
        st.subheader("Forecast vs Actual")
        fig_forecast = plot_forecast_results(
            results,
            title=f"{module_type} - {model_type} ({strategy})"
        )
        st.plotly_chart(fig_forecast, width="stretch")

        # Results table
        with st.expander("View Forecast Table"):
            st.dataframe(results['forecasts'])

        # Debug view - show alignment verification
        with st.expander("Debug: Verify Data Alignment"):
            st.write("**First 5 rows of Test Set:**")
            st.dataframe(test_df.head(5))
            st.write("**First 5 rows of Forecast Results:**")
            st.dataframe(results['forecasts'].head(5))
            st.write("**Note:** The 'y' values from Test Set should match 'y_true' values in Forecast Results")

        # Download results
        st.subheader("Download Results")
        csv = results['forecasts'].to_csv(index=False)
        st.download_button(
            label="Download Forecast CSV",
            data=csv,
            file_name=f"forecast_{module_type}_{model_type}_{strategy.replace(' ', '_')}.csv",
            mime="text/csv",
            width="stretch"
        )



def show_getting_started():
    # Show instructions if no data loaded
    st.info("Please load data from the sidebar to get started")

    st.markdown("""
    ### Getting Started

    1. **Choose a data source:**
       - Upload your own CSV file with datetime and value columns
       - Or select a pre-loaded sample dataset

    2. **Configure forecasting:**
       - Select forecasting module (Statistical, ML, or Neural)
       - Choose a specific model
       - Pick a forecasting strategy
       - Adjust parameters as needed

    3. **Run forecast and analyze results:**
       - View performance metrics (MAE, RMSE, MAPE)
       - Visualize forecast vs actual values
       - Download results as CSV

    ### Forecasting Strategies

    - **One-step forecast**: each test period is forecast from the real values before it
      (`cross_validation` with h=1; the model is trained once). The easiest test, not a real deployment.
    - **Multi-step recursive**: a one-step model fed its own forecasts until the horizon is covered.
    - **Multi-output direct**: the whole horizon at once, from real data only. MLForecast trains one
      model per step (`max_horizon`); NeuralForecast trains one network with one output per step.

    ### Module Capabilities

    | Module | One-step | Recursive | Direct |
    |--------|----------|-----------|--------|
    | StatsForecast | Yes | Yes | No |
    | MLForecast | Yes | Yes | Yes |
    | NeuralForecast | Yes | Yes | Yes |
    """)



if __name__ == "__main__":
    main()
