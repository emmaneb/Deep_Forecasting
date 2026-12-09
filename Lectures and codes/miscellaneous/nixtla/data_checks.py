"""
data_checks.py
Turns whatever the user uploads into a clean Nixtla series (unique_id, ds, y), or explains
in plain words why it cannot.

No Streamlit in here: every function returns data plus messages, and the app decides how to
show them. That keeps the checks testable from a plain Python shell.

The problems it handles:
- a broken CSV: empty, unreadable encoding, wrong delimiter, one column only, not a CSV at all
- no date column: no column parses as dates
- a non-numeric target: text, or numbers with thousands separators and currency signs
- duplicate dates, missing dates (gaps) and irregular dates
- too few rows for the horizon and back-test windows asked for (see benchmark.feasibility)
"""

from __future__ import annotations

import csv
import io
import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


class DataError(ValueError):
    """A problem with the data the user can fix. The message is shown to them as is."""


@dataclass
class PreparedSeries:
    """The cleaned series and what was done to it."""
    df: pd.DataFrame                      # unique_id, ds, y: sorted, regular, no missing values
    freq: Optional[str]                   # pandas frequency inferred from the dates, or None
    warnings: List[str] = field(default_factory=list)


# Share of a column that must parse for it to count as a date / numeric column.
MIN_PARSE_SHARE = 0.8
# Largest share of the regular calendar that may be missing and still be filled in.
MAX_GAP_SHARE = 0.2
MIN_ROWS = 10


# --------------------------------------------------------------------------------------
# 1. Reading the file
# --------------------------------------------------------------------------------------
def read_csv_safely(raw: bytes) -> Tuple[pd.DataFrame, List[str]]:
    """Read uploaded bytes as a CSV, or raise DataError saying what is wrong with it."""
    notes: List[str] = []
    if raw is None or len(raw.strip()) == 0:
        raise DataError("The file is empty.")
    if b"\x00" in raw[:4096]:
        raise DataError("This does not look like a text CSV file (it contains binary data). "
                        "If it is an Excel file, save it as CSV first.")

    text = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(encoding)
            if encoding != "utf-8-sig":
                notes.append(f"The file is not UTF-8; it was read as {encoding}.")
            break
        except UnicodeDecodeError:
            continue
    if text is None:  # latin-1 decodes any bytes, so this is only a safety net
        raise DataError("The file's text encoding could not be read. Save it as UTF-8 CSV.")

    # Guess the delimiter among the usual ones only (an unrestricted sniffer can pick a letter).
    try:
        sep = csv.Sniffer().sniff(text[:20000], delimiters=",;	|").delimiter
    except csv.Error:
        sep = ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, engine="python")
    except pd.errors.EmptyDataError:
        raise DataError("The file has no columns to read.")
    except (pd.errors.ParserError, csv.Error) as e:
        raise DataError(f"The CSV could not be parsed: rows have different numbers of fields "
                        f"or the quoting is broken ({first_line(e)}).")
    except Exception as e:  # anything else pandas may throw on a malformed file
        raise DataError(f"The CSV could not be read: {first_line(e)}")

    df.columns = [str(c).strip() for c in df.columns]
    # Spreadsheet exports often end with blank rows (";;;;") or carry unnamed blank columns.
    blank_rows = int(df.isna().all(axis=1).sum())
    blank_cols = [c for c in df.columns if df[c].isna().all()]
    if blank_rows:
        df = df.dropna(how="all")
        notes.append(f"{blank_rows} empty row(s) were ignored.")
    if blank_cols:
        df = df.drop(columns=blank_cols)
        notes.append(f"{len(blank_cols)} empty column(s) were ignored ({', '.join(blank_cols)}).")
    if sep != ",":
        converted = _decimal_commas(df)
        if converted:
            notes.append("Numbers written with a decimal comma (e.g. 2,6) were read as 2.6, in: "
                         + ", ".join(converted) + ".")
    if df.empty:
        raise DataError("The CSV has a header but no data rows.")
    if df.shape[1] < 2:
        raise DataError(f"Only one column was found ('{df.columns[0]}'). The app needs a date "
                        "column and a value column; check the delimiter of the file.")
    if pd.Index(df.columns).duplicated().any():
        dupes = sorted(set(pd.Index(df.columns)[pd.Index(df.columns).duplicated()]))
        raise DataError(f"Column names repeat: {dupes}. Give every column a unique name.")
    return df, notes


_DECIMAL_COMMA = r"^-?(\d{1,3}(\.\d{3})+|\d+),\d+$"  # 2,6  or  1.234,5


def _decimal_commas(df: pd.DataFrame) -> List[str]:
    """In a file not separated by commas, a comma inside a number is a decimal comma (European format).
    Convert the text columns whose values are mostly such numbers; return their names."""
    converted = []
    for c in df.columns:
        if df[c].dtype != object:
            continue
        values = df[c].dropna().astype(str).str.strip()
        if values.empty or values.str.match(_DECIMAL_COMMA).sum() == 0:
            continue
        numeric = values.str.match(_DECIMAL_COMMA) | values.str.match(r"^-?\d+$")
        if numeric.mean() >= MIN_PARSE_SHARE:
            text = df[c].astype(str).str.strip().str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
            df[c] = pd.to_numeric(text.where(df[c].notna()), errors="coerce")
            converted.append(c)
    return converted


def first_line(e: Exception) -> str:
    return str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__


# --------------------------------------------------------------------------------------
# 2. Finding the date and value columns
# --------------------------------------------------------------------------------------
def parse_dates(s: pd.Series) -> pd.Series:
    """Parse a column as dates; values that do not parse become NaT."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if pd.api.types.is_numeric_dtype(s):
        # Bare numbers: only years (e.g. 1990, 2023) are taken as dates.
        if s.dropna().between(1000, 2999).all() and (s.dropna() % 1 == 0).all():
            return pd.to_datetime(s.astype("Int64").astype(str), format="%Y", errors="coerce")
        return pd.Series(pd.NaT, index=s.index)
    text = s.astype(str).str.strip().where(s.notna())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "could not infer format" warnings
        month_first = pd.to_datetime(text, errors="coerce")
        if month_first.notna().sum() == s.notna().sum():
            return month_first
        # Day-first dates (10/03/2004 = 10 March, common outside the US) fail month-first from day 13 on.
        day_first = pd.to_datetime(text, errors="coerce", dayfirst=True)
    return day_first if day_first.notna().sum() > month_first.notna().sum() else month_first


def parse_numbers(s: pd.Series) -> pd.Series:
    """Parse a column as numbers, accepting '1,234.5', '$12', '45%', ' 3 '. Others become NaN."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    cleaned = (s.astype(str).str.strip()
               .str.replace(r"[,\s$€£%]", "", regex=True)
               .replace({"": np.nan, "nan": np.nan, "NaN": np.nan, "NA": np.nan, "null": np.nan}))
    return pd.to_numeric(cleaned, errors="coerce")


def share_parsed(parsed: pd.Series, original: pd.Series) -> float:
    present = original.notna()
    return float(parsed[present].notna().mean()) if present.any() else 0.0


def guess_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    """Best guess at (date column, value column); None where nothing qualifies."""
    date_col = None
    for c in df.columns:
        if share_parsed(parse_dates(df[c]), df[c]) >= MIN_PARSE_SHARE:
            date_col = c
            break
    value_col = None
    for c in df.columns:
        if (c != date_col and not _is_row_counter(df[c])
                and share_parsed(parse_numbers(df[c]), df[c]) >= MIN_PARSE_SHARE):
            value_col = c
            break
    return date_col, value_col


def _is_row_counter(s: pd.Series) -> bool:
    """A column that only numbers the rows (0, 1, 2, ... or 1, 2, 3, ...), like the unnamed first column
    pandas writes when a table is saved with its index. Never a good thing to forecast."""
    values = pd.to_numeric(s, errors="coerce")
    if len(values) < 3 or values.isna().any():
        return False
    steps = values.diff().dropna()
    return bool((steps == 1).all() and values.iloc[0] in (0, 1))


def _missing_code(y: pd.Series) -> Optional[float]:
    """A negative placeholder such as -200 or -999 used for missing readings: the column's minimum, repeated
    in at least 1% of the rows, while nearly all other values are not negative. None if there is none."""
    values = y.dropna()
    if len(values) < 20:
        return None
    low = values.min()
    n_low = int((values == low).sum())
    rest = values[values != low]
    if low >= 0 or n_low < max(3, 0.01 * len(values)) or rest.empty:
        return None
    return float(low) if (rest >= 0).mean() >= 0.95 else None


# --------------------------------------------------------------------------------------
# 3. Building a regular series
# --------------------------------------------------------------------------------------
def infer_frequency(ds: pd.Series) -> Optional[str]:
    """The pandas frequency of sorted, unique dates; tolerates a few gaps. None if irregular."""
    ds = pd.DatetimeIndex(ds)
    if len(ds) < 3:
        return None
    freq = pd.infer_freq(ds)
    if freq:
        return freq
    # With gaps infer_freq gives up: try the usual calendars and keep the smallest one
    # that contains every date.
    weekday = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"][ds[0].dayofweek]
    candidates = ["h", "D", "B", f"W-{weekday}", "MS", "ME", "QS", "QE", "YS", "YE"]
    best = None
    for f in candidates:
        try:
            grid = pd.date_range(ds.min(), ds.max(), freq=f)
        except Exception:
            continue
        if len(grid) and ds.isin(grid).all() and (best is None or len(grid) < best[1]):
            best = (f, len(grid))
    return best[0] if best else None


def _unit_name(freq: str) -> str:
    """'days', 'weeks', 'months'... for a pandas frequency, for messages."""
    for prefix, unit in (("h", "hours"), ("D", "days"), ("B", "business days"), ("W", "weeks"),
                         ("M", "months"), ("Q", "quarters"), ("Y", "years"), ("A", "years")):
        if freq.upper().startswith(prefix.upper()):
            return unit
    return "periods"


def prepare_series(df: pd.DataFrame, date_col: str, value_col: str,
                   unique_id: str = "series_1") -> PreparedSeries:
    """Validate the two chosen columns and return a regular, gap-free series."""
    notes: List[str] = []
    if date_col not in df.columns:
        raise DataError(f"Column '{date_col}' is not in the data.")
    if value_col not in df.columns:
        raise DataError(f"Column '{value_col}' is not in the data.")
    if date_col == value_col:
        raise DataError("The date column and the value column are the same column. Pick two different ones.")

    ds = parse_dates(df[date_col])
    ok_dates = share_parsed(ds, df[date_col])
    if ok_dates < MIN_PARSE_SHARE:
        sample = ", ".join(map(repr, df[date_col].dropna().astype(str).head(3)))
        raise DataError(f"Column '{date_col}' is not a date column: only {ok_dates:.0%} of its values "
                        f"parse as dates (e.g. {sample}). Choose the column that holds the dates.")

    y = parse_numbers(df[value_col])
    ok_values = share_parsed(y, df[value_col])
    if ok_values < MIN_PARSE_SHARE:
        bad = df[value_col][y.isna() & df[value_col].notna()].astype(str).head(3).tolist()
        raise DataError(f"Column '{value_col}' is not numeric: only {ok_values:.0%} of its values are "
                        f"numbers (e.g. {bad}). Choose a numeric column as the target.")
    if not pd.api.types.is_numeric_dtype(df[value_col]):
        notes.append(f"'{value_col}' was stored as text; it was converted to numbers.")
    code = _missing_code(y)
    if code is not None:
        n_code = int((y == code).sum())
        y = y.mask(y == code)
        notes.append(f"The value {code:g} appears {n_code} times in '{value_col}', far below every other value, so it "
                     "was taken as a 'missing' code (some data sources write missing readings that way) and "
                     "those readings were filled in.")

    out = pd.DataFrame({"ds": ds, "y": y})
    n_bad_dates = int(out["ds"].isna().sum())
    if n_bad_dates:
        notes.append(f"{n_bad_dates} row(s) with an unreadable date were dropped.")
        out = out.dropna(subset=["ds"])
    if getattr(out["ds"].dt, "tz", None) is not None:
        out["ds"] = out["ds"].dt.tz_localize(None)
        notes.append("Time zones were removed from the dates.")

    n_dupes = int(out["ds"].duplicated().sum())
    if n_dupes:
        out = out.groupby("ds", as_index=False)["y"].mean()
        notes.append(f"{n_dupes} row(s) repeat a date already in the data (data recorded several times a day, "
                     "for example), so each date's values were averaged into one.")
    out = out.sort_values("ds").reset_index(drop=True)

    n_nan = int(out["y"].isna().sum())  # counted before gaps add rows of their own
    freq = infer_frequency(out["ds"])
    if freq is None:
        notes.append("The dates are irregular, so no frequency could be inferred. Pick the "
                     "frequency in the sidebar; the dates must match it for the models to run.")
    else:
        grid = pd.date_range(out["ds"].min(), out["ds"].max(), freq=freq)
        missing = len(grid) - len(out)
        if missing > 0:
            if missing / len(grid) > MAX_GAP_SHARE:
                unit = _unit_name(freq)
                raise DataError(f"Your dates have too many gaps: {missing} of the {len(grid)} {unit} between the "
                                f"first and the last date ({missing/len(grid):.0%}) have no row, too many to fill in "
                                f"automatically (frequency '{freq}'). Add the missing {unit}, or total your data "
                                "by week or month first.")
            out = out.set_index("ds").reindex(grid).rename_axis("ds").reset_index()
            notes.append(f"{missing} missing date(s) in the '{freq}' calendar were added and their "
                         "values filled by linear interpolation.")

    if out["y"].isna().any():
        out["y"] = out["y"].interpolate(limit_direction="both")
    if n_nan:
        notes.append(f"{n_nan} missing value(s) were filled by linear interpolation.")
    if not np.isfinite(out["y"]).all():
        raise DataError(f"'{value_col}' contains infinite values. Remove them first.")
    if len(out) < MIN_ROWS:
        raise DataError(f"Only {len(out)} usable rows. Forecasting and back-testing need at least {MIN_ROWS}.")
    if out["y"].nunique() == 1:
        notes.append("The target is constant: every model will forecast the same value.")

    out.insert(0, "unique_id", unique_id)
    return PreparedSeries(df=out, freq=freq, warnings=notes)
