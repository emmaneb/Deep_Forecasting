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

runpy.run_path(str(APP_DIR / "streamlit_app.py"), run_name="__main__")
