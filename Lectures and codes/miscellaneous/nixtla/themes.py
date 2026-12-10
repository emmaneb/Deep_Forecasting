"""
Look and feel: one theme per sample dataset (colors, logo, banner illustration) and a default for uploads.

Streamlit's own theme (.streamlit/config.toml) is fixed when the app starts, so the per-dataset colors are
applied with a small stylesheet that the app adds on every run. Its selectors use Streamlit's data-testid
attributes (stable between versions), never its generated class names. The illustrations are drawn here
as SVG, so they recolor with the theme and need no image files.
"""
import base64
from dataclasses import dataclass, replace
from typing import Optional


@dataclass(frozen=True)
class Theme:
    key: str
    primary: str       # buttons, selected options, tiles; white text on it has contrast >= 4.5:1
    deep: str          # hover state, headings and links on white
    light: str         # second stop of the banner gradient
    soft: str          # sidebar background
    accent: str        # the cheerful second color (sun, badge, banner label); dark text on it
    icon: str          # which drawing to use, see _ICONS
    label: str         # shown on the banner, e.g. "Example: airline passengers"


NAVY = "#1F2A44"  # text color, also used on the accent color

DEFAULT = Theme("default", "#4757D6", "#2F3AA8", "#7B8CFF", "#F1F3FF", "#FFC83D", "chart", "")
THEMES = {
    "airline": Theme("airline", "#1A6AD1", "#0E4A99", "#55A6FF", "#EAF4FF", "#FFC83D", "plane",
                     "Example: airline passengers"),
    "energy": Theme("energy", "#0B7F57", "#07603F", "#3CC48F", "#E8F7F0", "#FFD43B", "bolt",
                    "Example: household energy use"),
    "retail": Theme("retail", "#D1336A", "#A3204F", "#FF7FA6", "#FFF0F5", "#FFB020", "bag",
                    "Example: retail sales"),
    "temperature": Theme("temperature", "#C2461A", "#A23A0F", "#FF9A5C", "#FFF3EC", "#4FB3FF", "thermo",
                         "Example: daily temperature"),
    # No sample dataset uses it: offered only as a look for uploaded files.
    "finance": Theme("finance", "#0E6B73", "#094B51", "#3FA7A8", "#E8F5F5", "#F2B630", "bars", ""),
}
# Sample dataset names start with these words (see sample_data.DATASETS).
_DATASET_THEMES = {"AirPassengers": "airline", "Energy": "energy", "Retail": "retail", "Temperature": "temperature"}


# The looks offered for an uploaded file: the sample datasets' themes under general names.
UPLOAD_LOOKS = {"Plain": None, "Travel": "airline", "Energy": "energy", "Retail": "retail", "Weather": "temperature",
                "Finance": "finance"}


def theme_for(source: Optional[str], dataset: Optional[str], upload_look: Optional[str] = None) -> Theme:
    """The theme for the data the user picked: a sample dataset's own theme, the look chosen for an
    uploaded file (without the "Example: ..." label, since it is the user's own data), else the default."""
    if source == "Sample Dataset" and dataset:
        for prefix, key in _DATASET_THEMES.items():
            if dataset.startswith(prefix):
                return THEMES[key]
    if source == "Upload CSV" and UPLOAD_LOOKS.get(upload_look):
        return replace(THEMES[UPLOAD_LOOKS[upload_look]], label="")
    return DEFAULT


# --- drawings (on a 100 x 100 grid, drawn in the foreground color) --------------------------------------
_ICONS = {
    # An airliner seen from above, flying up and to the right.
    "plane": """<g transform="rotate(45 50 50)" fill="{fg}">
        <rect x="45" y="12" width="10" height="72" rx="5"/>
        <polygon points="50,36 90,58 90,66 50,54 10,66 10,58"/>
        <polygon points="50,72 66,82 66,87 50,82 34,87 34,82"/></g>""",
    "bolt": """<polygon fill="{fg}" points="57,8 24,56 46,56 39,92 77,40 55,40 68,8"/>""",
    "bag": """<rect x="22" y="38" width="56" height="50" rx="9" fill="{fg}"/>
        <path d="M37 44 V32 a13 13 0 0 1 26 0 V44" fill="none" stroke="{fg}" stroke-width="7" stroke-linecap="round"/>""",
    "thermo": """<rect x="40" y="10" width="20" height="62" rx="10" fill="none" stroke="{fg}" stroke-width="7"/>
        <circle cx="50" cy="76" r="15" fill="{fg}"/><rect x="46" y="34" width="8" height="40" rx="4" fill="{fg}"/>""",
    "chart": """<polyline points="14,74 36,50 54,62 84,26" fill="none" stroke="{fg}" stroke-width="9"
        stroke-linecap="round" stroke-linejoin="round"/><circle cx="84" cy="26" r="7" fill="{fg}"/>""",
    # Three rising bars on a baseline.
    "bars": """<g fill="{fg}"><rect x="16" y="60" width="17" height="26" rx="3"/>
        <rect x="41" y="44" width="17" height="42" rx="3"/><rect x="66" y="26" width="17" height="60" rx="3"/>
        <rect x="10" y="88" width="80" height="5" rx="2.5"/></g>""",
}
# A small extra in the accent color, placed where each drawing leaves room.
_EXTRAS = {
    "plane": '<circle cx="22" cy="22" r="11" fill="{accent}"/>',
    "bolt": '<circle cx="80" cy="76" r="9" fill="{accent}"/>',
    "bag": '<circle cx="50" cy="63" r="8" fill="{accent}"/>',
    "thermo": '<circle cx="80" cy="24" r="9" fill="{accent}"/>',
    "chart": '<circle cx="84" cy="26" r="4" fill="{accent}"/>',
    "bars": '<circle cx="26" cy="30" r="12" fill="{accent}"/>',  # a gold coin
}


def logo_svg(t: Theme) -> str:
    """Square badge for the top of the sidebar: the drawing in white on the theme color."""
    body = _ICONS[t.icon].format(fg="#FFFFFF") + _EXTRAS[t.icon].format(accent=t.accent)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100" height="100">'
            f'<rect width="100" height="100" rx="24" fill="{t.primary}"/>'
            f'<g transform="translate(14 14) scale(0.72)">{body}</g></svg>')


def _banner_art(t: Theme) -> str:
    """The banner's illustration: the drawing on a pale disc, with a few accent dots around it."""
    body = _ICONS[t.icon].format(fg=t.deep) + _EXTRAS[t.icon].format(accent=t.accent)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 140 140" width="140" height="140" aria-hidden="true">'
            f'<circle cx="70" cy="70" r="62" fill="#FFFFFF" opacity="0.92"/>'
            f'<circle cx="124" cy="22" r="8" fill="{t.accent}"/><circle cx="16" cy="118" r="6" fill="{t.accent}"/>'
            f'<circle cx="128" cy="112" r="4" fill="#FFFFFF" opacity="0.7"/>'
            f'<g transform="translate(30 30) scale(0.8)">{body}</g></svg>')


def banner_html(t: Theme, title: str, subtitle: str) -> str:
    label = f'<div class="fc-label">{t.label}</div>' if t.label else ""
    # st.html removes inline <svg>, so the drawing goes in as an image.
    art = base64.b64encode(_banner_art(t).encode()).decode()
    return (f'<div class="fc-banner"><div class="fc-text">{label}<h1>{title}</h1><p>{subtitle}</p></div>'
            f'<div class="fc-art"><img src="data:image/svg+xml;base64,{art}" width="140" height="140" alt=""></div></div>')


def css(t: Theme) -> str:
    p, d = t.primary, t.deep
    return f"""<style>
[data-testid="stSidebar"] {{ background-color: {t.soft}; border-top: 6px solid {p}; }}
[data-testid="stSidebarHeader"] img {{ height: 3.25rem; width: auto; max-width: 100%; }}

/* the theme color on Streamlit's widgets */
[data-testid="stBaseButton-primary"] {{ background-color: {p} !important; border-color: {p} !important; color: #FFFFFF !important; }}
[data-testid="stBaseButton-primary"]:hover {{ background-color: {d} !important; border-color: {d} !important; }}
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stDownloadButton"] button:hover {{ border-color: {p} !important; color: {d} !important; }}
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {{ background-color: {p} !important; border-color: {p} !important; }}
[data-testid="stCheckbox"][data-selected="true"] label > div:not([data-testid]) {{ background-color: {p} !important; border-color: {p} !important; }}
[data-testid="stMultiSelectTagsContainer"] [data-tag] {{ background-color: {p} !important; }}
[data-testid="stProgressBarTrack"] > div {{ background-color: {p} !important; }}
[data-testid="stSlider"] [role="group"] > div > div:first-child {{ background-image: none !important; background-color: rgba(31,42,68,0.14) !important; }}
[data-testid="stSlider"] div[style*="translate"] {{ background-color: {p} !important; }}
[data-testid="stSliderThumbValue"], [data-testid="stSliderThumbValue"] p {{ color: {d} !important; }}
[data-testid="stApp"] [data-focus-within="true"], [data-testid="stNumberInputContainer"]:focus-within {{ border-color: {p} !important; }}

/* friendlier tiles, headings and links */
[data-testid="stMetric"] {{ background: #FFFFFF; border: 1px solid rgba(31,42,68,0.10); border-top: 5px solid {p};
  border-radius: 16px; padding: 14px 18px; box-shadow: 0 2px 10px rgba(31,42,68,0.06); }}
[data-testid="stMetricValue"] {{ font-size: 1.6rem; font-weight: 700; }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{ white-space: normal !important; overflow: visible !important; }}
[data-testid="stMain"] [data-testid="stHeading"] h2 {{ color: {d}; }}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] a {{ color: {d}; }}

/* the banner at the top of the page */
.fc-banner {{ display: flex; align-items: center; justify-content: space-between; gap: 24px;
  background: linear-gradient(120deg, {p} 0%, {p} 50%, {t.light} 100%); border-radius: 22px; padding: 26px 32px; margin-bottom: 6px; }}
.fc-banner h1 {{ color: #FFFFFF; font-size: 2.3rem; font-weight: 800; margin: 6px 0 6px; padding: 0; line-height: 1.15; }}
.fc-banner p {{ color: #FFFFFF; margin: 0; font-size: 1.05rem; max-width: 680px; }}
.fc-label {{ display: inline-block; background: {t.accent}; color: {NAVY}; font-weight: 700; font-size: 0.82rem;
  border-radius: 999px; padding: 3px 12px; }}
.fc-art {{ flex: 0 0 auto; }}
@media (max-width: 640px) {{ .fc-art {{ display: none; }} .fc-banner {{ padding: 20px; }} }}
</style>"""
