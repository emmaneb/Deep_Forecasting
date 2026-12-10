# Nixtla (final project)

**Nixtla documentation:** [nixtlaverse.nixtla.io](https://nixtlaverse.nixtla.io) · [StatsForecast](https://nixtlaverse.nixtla.io/statsforecast) · [MLForecast](https://nixtlaverse.nixtla.io/mlforecast) · [NeuralForecast](https://nixtlaverse.nixtla.io/neuralforecast) · [utilsforecast](https://nixtlaverse.nixtla.io/utilsforecast)

Nixtla's forecasting libraries (StatsForecast, MLForecast, NeuralForecast and utilsforecast), at the three horizons we
use all semester: one step ahead, multi-step and multi-output.

| What | Where |
|---|---|
| The guide: the three horizons, the Nixtla docs behind each, the cheat sheet | [`full_pipeline/README.md`](full_pipeline/README.md) |
| One module per library, the code behind the app | [`full_pipeline/`](full_pipeline) |
| The course modules redone with Nixtla (ETS, ARIMA, ML, MLP, RNN/LSTM) | [`individual models/`](individual%20models) |
| An app to try every model at every horizon | `streamlit_app.py` (with `sample_data.py`) |
| The packages | [`requirements.txt`](requirements.txt) |

The rest of this page sets it up on your computer.

---

# Setup on Mac and Windows

One conda environment, `nixtla`, runs everything in this folder: the three `full_pipeline` modules, the Streamlit
app and the notebooks in `individual models`. It takes about five minutes and 2 GB.

Tested on 2026-12-01 with Python 3.12: statsforecast 2.1.1, mlforecast 1.1.0, neuralforecast 3.4.0,
utilsforecast 0.2.17, scikit-learn 1.9.1, PyTorch 2.15 (Mac: Apple Silicon, macOS; Windows: CPU). Pages and
versions change: if something here no longer works, ask your coding agent to set it up (give it this page and your
operating system).

You need [Anaconda or Miniconda](https://www.anaconda.com/download) and a copy of this repository (clone it outside
OneDrive, iCloud or Google Drive folders).

Rather not install anything? Open a notebook on GitHub, click its **Open in Colab** badge, run the install cell, then
**Runtime → Restart session**.

---

## Mac (Apple Silicon or Intel)

Open **Terminal**.

**1. Create and activate the environment**

```bash
conda create -n nixtla python=3.12 -y
conda activate nixtla
```

**2. Go to this folder and install** (the quotes matter: the path has spaces)

```bash
cd "Deep_forecasting-USU/Lectures and codes/miscellaneous/nixtla"
pip install -r requirements.txt
```

PyTorch comes with NeuralForecast. On a Mac the normal pip build is the right one: there is no separate PyTorch step.

**3. XGBoost and LightGBM need OpenMP on a Mac.** Check:

```bash
python -c "import xgboost, lightgbm; print('ok')"
```

If it fails with `Library not loaded: @rpath/libomp.dylib`, install OpenMP with [Homebrew](https://brew.sh) and check
again:

```bash
brew install libomp
```

Without it everything else still runs; XGBoost and LightGBM just drop out of the model list.

**4. Register the environment for Jupyter and VS Code**

```bash
python -m ipykernel install --user --name nixtla --display-name "Python 3.12 (nixtla)"
```

When you open a notebook, pick the kernel **Python 3.12 (nixtla)**.

**Two things the code already handles on a Mac** (good to know when you write your own):

- **The LSTM runs on the CPU, not the Apple GPU.** PyTorch cannot run `LSTM(recurrent=True)` on the Apple GPU (MPS):
  it stops with "LSTM with projections is not currently supported with MPS". `df_neuralforecast.py` uses the CPU on a
  Mac. In your own code, add `accelerator="cpu"` to the model: `LSTM(h=12, input_size=12, recurrent=True, accelerator="cpu")`.
  These networks are small, so the CPU is fast enough.
- **PyTorch uses one thread on a Mac.** PyTorch, scikit-learn, XGBoost and LightGBM each bring their own copy of
  OpenMP (the library that runs code on several cores). In one Python process (a notebook, the Streamlit app), a
  network trained after the other models can freeze for good or crash the kernel. `df_neuralforecast.py` calls
  `torch.set_num_threads(1)` on a Mac to avoid it. In your own notebook, put `import torch; torch.set_num_threads(1)`
  in the first cell.

---

## Windows

Open **Anaconda Prompt** from the Start menu.

**1. Create and activate the environment**

```bash
conda create -n nixtla python=3.12 -y
conda activate nixtla
```

**2. NVIDIA graphics card only: install PyTorch for it first.** Otherwise pip gives you the CPU-only build. You do not
need the CUDA Toolkit, only an up-to-date NVIDIA driver (`nvidia-smi` shows it). No NVIDIA card? Skip this step.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu132
```

`cu132` is the CUDA 13.2 build we tested; pick the one the selector at
[pytorch.org](https://pytorch.org/get-started/locally/) gives you for your driver. Install PyTorch with pip, not
`conda install pytorch`: PyTorch no longer publishes packages on its conda channel.

**3. Go to this folder and install** (the quotes matter: the path has spaces)

```bash
cd "Deep_forecasting-USU\Lectures and codes\miscellaneous\nixtla"
pip install -r requirements.txt
```

**4. Register the environment for Jupyter and VS Code**

```bash
python -m ipykernel install --user --name nixtla --display-name "Python 3.12 (nixtla)"
```

When you open a notebook, pick the kernel **Python 3.12 (nixtla)**.

---

## Check it (Mac and Windows)

```bash
python -c "import statsforecast, mlforecast, neuralforecast, utilsforecast, torch; print(torch.__version__, torch.cuda.is_available())"
```

`True` at the end means PyTorch sees an NVIDIA GPU; `False` is normal on a Mac or a laptop without one. The networks
here train fine on a CPU.

## Run the pipeline

From the `nixtla` folder, with `conda activate nixtla`:

```bash
cd full_pipeline
python df_statsforecast.py
python df_mlforecast.py
python df_neuralforecast.py
cd ..
```

Each prints three examples (one step ahead, multi-step, multi-output) in a few seconds. Then the app:

```bash
streamlit run streamlit_app.py
```

It opens in your browser at http://localhost:8501. The first choice in the sidebar is **Who is using the app?**

**I'm new to forecasting** (the default) is for people with no forecasting background: pick your data (CSV upload
or an example) and how far ahead to forecast, then **Make my forecast**. The app detects the frequency and the
repeating pattern, tests five methods (ARIMA, exponential smoothing, same-as-last-season, LightGBM, N-HiTS) on
past periods sized to the data, keeps the most accurate, forecasts ahead with it (with a likely range) and writes
a plain-language explanation. The choices it makes are in `simple_mode.py`.

**I know forecasting** has every control, in two modes:

- **Compare models**: pick models from all three libraries (e.g. AutoARIMA, AutoETS, SeasonalNaive, LightGBM,
  NHITS), a horizon and a number of back-test windows, then **Run back-test**. Each library's `cross_validation`
  runs over the same windows; the leaderboard averages MAE, RMSE, sMAPE and MASE over the windows and ranks the
  models, and a plot overlays the top 2-5. **Forecast ahead** fits any model on the whole series and forecasts
  past its end. **Transform the data** (section 2) trains the models on the square root, the log or the log of (1 + value) of the series; every forecast is transformed back before scoring, so the leaderboard stays in the data's units (SeasonalNaive's scores do not change, a handy check). On AirPassengers the square root lowers AutoARIMA's MASE from 0.95 to 0.57. **Save / load configuration** stores every setting as a JSON file.
- **Single model**: one module, one model, one strategy, then **Run Forecast**.

**Explain the results** asks Claude for a reading of the back-test, written for a forecasting student or, in
the new-to-forecasting mode, for a non-technical reader (automatically, as soon as the forecast is ready). It
needs an Anthropic API key in `.streamlit/secrets.toml` next to `streamlit_app.py` (run `streamlit run` from this
folder), never committed:

```toml
ANTHROPIC_API_KEY = "sk-ant-..."
```

On Streamlit Cloud, paste the same line into the app's **Settings → Secrets**. Only summary statistics and the
scores are sent, never the data itself; the panel shows the exact text. Each explanation costs a few cents, and
each visitor can ask for at most 10 per session.

**Look and feel.** The base theme (colors, the Nunito font, rounded corners) is in `.streamlit/config.toml`;
keep the copies in the repository root and in `nixtla_app/.streamlit/` identical, since Streamlit reads the file
from the folder it is started in. Each sample dataset has its own theme in `themes.py` (airline passengers: blue,
white and yellow with an airplane; energy: green with a lightning bolt; retail: pink with a shopping bag;
temperature: orange with a thermometer). Uploads use the default indigo theme; once a file is uploaded, a **Choose a look** box under it offers Plain, Travel, Energy, Retail, Weather or Finance (teal and gold with rising bars; the others are the sample datasets' themes), without the "Example" label. The choice is remembered for the next upload. A theme is a few colors and a
drawing, so adding one is a new entry in `THEMES`. Streamlit cannot change its theme while running, so the app
adds a small stylesheet on each run; it targets Streamlit's `data-testid` attributes, which a future Streamlit
release could rename (the app would still work, just in the base colors).

**Long runs.** The progress bar names the model being tested ("model 2 of 5") and counts a neural network's training steps. AutoARIMA's time grows about with the cube of the series length (one fit on the 3,265-month sunspot series takes about 4 minutes on a laptop, 600 rows take 2 seconds), so the app warns before a run where it would take minutes; leaving AutoARIMA out makes such runs fast. The new-to-forecasting mode leaves ARIMA out by itself when it would take 2 minutes or more (from about 1,550 rows) and says so above the forecast button.

Stop it with `Ctrl+C` in the terminal. The back-test logic lives in `benchmark.py`, the input checks (broken CSV,
no date column, text target, gaps, too few rows) in `data_checks.py`; neither imports Streamlit. For an uploaded file the app guesses the date and value columns, but both are always shown as boxes in the sidebar so you can pick others. European files (`;` separated, day-first dates such as 10/03/2004, decimal commas such as 2,6) are read correctly; empty rows and columns are skipped, and a repeated negative placeholder far below every other value (e.g. -200 in the UCI Air Quality data) is treated as missing.

## Deploy on Streamlit Community Cloud

Streamlit Cloud cannot install packages for an app whose path has spaces, so the deployment goes through
[`nixtla_app/`](../../../nixtla_app) at the repository root: a two-line entry script that runs this app, the
cloud `requirements.txt` (PyTorch's CPU build, no 3 GB of CUDA libraries) and `packages.txt` (`libgomp1` for
LightGBM).

At [share.streamlit.io](https://share.streamlit.io), **Create app** → the repository and branch, **Main file
path** `nixtla_app/streamlit_app.py`, **Advanced settings → Python 3.12**, **Deploy**. The first build takes
5-10 minutes; the free tier is a small CPU, so keep the neural networks' max steps around 100-300.

## When something goes wrong

| Message | Fix |
|---|---|
| `ModuleNotFoundError: No module named ...` | The notebook or terminal is not using the `nixtla` environment: `conda activate nixtla`, or pick the **Python 3.12 (nixtla)** kernel |
| `Library not loaded: @rpath/libomp.dylib` (Mac) | `brew install libomp` (step 3 above) |
| `LSTM with projections is not currently supported with MPS` (Mac) | Add `accelerator="cpu"` to the LSTM |
| A network never finishes, or the kernel dies, after other models ran (Mac) | `import torch; torch.set_num_threads(1)` in the first cell, then restart the kernel |
| `torch.cuda.is_available()` is `False` on a PC with an NVIDIA card (Windows) | `pip uninstall torch -y`, then step 2 |
