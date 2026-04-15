from __future__ import annotations

import datetime as dt
from io import BytesIO
from typing import Mapping

import pandas as pd
from pandas.api.types import is_datetime64tz_dtype, is_object_dtype


def _sanitize_sheet_name(name: str) -> str:
    # Excel limits: <=31 chars, cannot contain: : \ / ? * [ ]
    invalid = {":", "\\", "/", "?", "*", "[", "]"}
    cleaned = "".join("_" if ch in invalid else ch for ch in name).strip()
    if not cleaned:
        cleaned = "Sheet"
    return cleaned[:31]


def _strip_tz_value(value: object) -> object:
    if isinstance(value, pd.Timestamp) and value.tz is not None:
        # Convert to timezone-naive (UTC) timestamp for Excel compatibility.
        return value.tz_convert(None)
    if isinstance(value, dt.datetime) and value.tzinfo is not None:
        # Drop tzinfo; Excel does not support tz-aware datetimes.
        return value.replace(tzinfo=None)
    return value


def _make_excel_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with timezone-aware datetimes converted to tz-naive."""

    out = df.copy()
    for col in out.columns:
        s = out[col]
        if is_datetime64tz_dtype(s):
            out[col] = s.dt.tz_convert(None)
            continue
        if is_object_dtype(s.dtype):
            sample = s.dropna().head(50).tolist()
            needs_strip = False
            for v in sample:
                if isinstance(v, pd.Timestamp) and v.tz is not None:
                    needs_strip = True
                    break
                if isinstance(v, dt.datetime) and v.tzinfo is not None:
                    needs_strip = True
                    break
            if needs_strip:
                out[col] = s.map(_strip_tz_value)
    return out


def exportar_excel_en_memoria(dataframes_dict: Mapping[str, pd.DataFrame]) -> BytesIO:
    """Exporta multiples DataFrames a un Excel en memoria (BytesIO).

    Args:
        dataframes_dict: mapping de nombre_de_hoja -> DataFrame

    Returns:
        BytesIO posicionado al inicio, listo para usar en `st.download_button`.
    """

    if dataframes_dict is None or not isinstance(dataframes_dict, Mapping):
        raise TypeError("dataframes_dict must be a mapping of sheet_name -> pandas DataFrame")

    buffer = BytesIO()

    used_names: set[str] = set()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        for sheet_name, df in dataframes_dict.items():
            if df is None:
                continue
            if not isinstance(df, pd.DataFrame):
                raise TypeError(f"Expected DataFrame for sheet {sheet_name!r}, got {type(df).__name__}")

            base_name = _sanitize_sheet_name(str(sheet_name))
            name = base_name
            i = 2
            while name in used_names:
                suffix = f"_{i}"
                name = (base_name[: 31 - len(suffix)] + suffix)[:31]
                i += 1
            used_names.add(name)

            _make_excel_safe(df).to_excel(writer, sheet_name=name, index=False)

    buffer.seek(0)
    return buffer


__all__ = ["exportar_excel_en_memoria"]
