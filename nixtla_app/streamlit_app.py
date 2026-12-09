"""
Entry point for Streamlit Community Cloud.

Streamlit Cloud runs `pip install -r <app folder>/requirements.txt` without quoting the path, so an app
inside "Lectures and codes/..." (spaces) cannot install its packages. This folder has no spaces: it holds
the cloud requirements and runs the real app, which stays in Lectures and codes/miscellaneous/nixtla.
"""
import runpy
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent / "Lectures and codes" / "miscellaneous" / "nixtla"
for path in (APP_DIR, APP_DIR / "full_pipeline"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# Streamlit reruns this file but keeps imported modules in memory. After a new commit is pulled, the
# app's own helpers (benchmark, data_checks, ...) would stay the old versions and the new app code would
# fail to import names from them. Forget them so each run imports the current files. Libraries such as
# statsforecast stay loaded, so this costs only a fraction of a second.
for name, module in list(sys.modules.items()):
    file = getattr(module, "__file__", None) or ""
    if file and Path(file).resolve().is_relative_to(APP_DIR):
        del sys.modules[name]

runpy.run_path(str(APP_DIR / "streamlit_app.py"), run_name="__main__")
