# Streamlit Cloud entry point for the Nixtla app

The app itself is in [`Lectures and codes/miscellaneous/nixtla`](../Lectures%20and%20codes/miscellaneous/nixtla).
This folder exists because Streamlit Community Cloud cannot install packages for an app whose path has spaces.

On [share.streamlit.io](https://share.streamlit.io): **Main file path** `nixtla_app/streamlit_app.py`,
**Advanced settings → Python 3.12**.

- `requirements.txt`: the app's packages, with PyTorch's CPU-only build
- `packages.txt`: `libgomp1`, which LightGBM needs on Linux
