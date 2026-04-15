from __future__ import annotations

from typing import Iterable

import pandas as pd


SUGGESTION_TO_POINTS: dict[str, int] = {
    "Sell": -1,
    "Neutral": 1,
    "Buy": 3,
    "Hold": 2,
}


def _normalize_tickers(tickers: Iterable[str] | None) -> list[str] | None:
    if tickers is None:
        return None
    normalized: list[str] = []
    for t in tickers:
        if not isinstance(t, str):
            raise TypeError(f"ticker must be str, got {type(t).__name__}")
        s = t.strip()
        if s:
            normalized.append(s)
    return normalized


def _get_suggestion_series(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    for c in candidates:
        if c in df.columns:
            return df[c]
    raise KeyError(f"None of the suggestion columns exist: {candidates!r}")


def combinar_sugerencias_fundamentales(
    df_ingresos_y_ganancias: pd.DataFrame | None = None,
    df_ratios: pd.DataFrame | None = None,
    df_deuda: pd.DataFrame | None = None,
    *,
    tickers: Iterable[str] | None = None,
    ticker_col: str = "Ticker",
) -> pd.DataFrame:
    """Combina sugerencias fundamentales en un unico DataFrame.

    Mantiene los nombres de columnas usados por el notebook para el score:
    - sugerencia_ingresosyganancias
    - sugerencia_ratiosfinancieros
    - sugerencia_deuda
    """

    base: pd.DataFrame
    tickers_list = _normalize_tickers(tickers)
    if tickers_list is not None:
        base = pd.DataFrame({ticker_col: tickers_list})
    else:
        all_tickers: set[str] = set()
        for df in (df_ingresos_y_ganancias, df_ratios, df_deuda):
            if df is not None and not df.empty and ticker_col in df.columns:
                all_tickers.update(df[ticker_col].astype(str).tolist())
        base = pd.DataFrame({ticker_col: sorted(t.strip() for t in all_tickers if str(t).strip())})

    out = base.copy()

    if df_ingresos_y_ganancias is not None and not df_ingresos_y_ganancias.empty:
        s = _get_suggestion_series(
            df_ingresos_y_ganancias,
            ["Sugerencia_ingresosyganancias", "sugerencia_ingresosyganancias"],
        )
        tmp = df_ingresos_y_ganancias[[ticker_col]].copy()
        tmp["sugerencia_ingresosyganancias"] = s
        out = out.merge(tmp.drop_duplicates(subset=[ticker_col]), on=ticker_col, how="left")
    else:
        out["sugerencia_ingresosyganancias"] = None

    if df_ratios is not None and not df_ratios.empty:
        s = _get_suggestion_series(
            df_ratios,
            ["Sugerencia_ratiosfinancieros", "sugerencia_ratiosfinancieros"],
        )
        tmp = df_ratios[[ticker_col]].copy()
        tmp["sugerencia_ratiosfinancieros"] = s
        out = out.merge(tmp.drop_duplicates(subset=[ticker_col]), on=ticker_col, how="left")
    else:
        out["sugerencia_ratiosfinancieros"] = None

    if df_deuda is not None and not df_deuda.empty:
        s = _get_suggestion_series(df_deuda, ["Sugerencia_deuda", "sugerencia_deuda"])
        tmp = df_deuda[[ticker_col]].copy()
        tmp["sugerencia_deuda"] = s
        out = out.merge(tmp.drop_duplicates(subset=[ticker_col]), on=ticker_col, how="left")
    else:
        out["sugerencia_deuda"] = None

    return out


def score_from_suggestion(value: object) -> int:
    """Mapea una sugerencia (Buy/Hold/Sell/Neutral) a puntos, igual que el notebook."""

    if value is None:
        return 0
    if isinstance(value, float) and pd.isna(value):
        return 0
    if not isinstance(value, str):
        return 0
    return SUGGESTION_TO_POINTS.get(value, 0)


def calcular_score_fundamental(
    df_sugerencias: pd.DataFrame,
    *,
    ticker_col: str = "Ticker",
    ingresos_col: str = "sugerencia_ingresosyganancias",
    ratios_col: str = "sugerencia_ratiosfinancieros",
    deuda_col: str = "sugerencia_deuda",
    score_col: str = "Score_Fundamental",
) -> pd.DataFrame:
    """Calcula el score fundamental (suma de puntos por cada sugerencia).

    Logica fiel al notebook:
    - Sell: -1
    - Neutral: +1
    - Hold: +2
    - Buy: +3
    - otros / None: 0
    """

    if df_sugerencias is None or not isinstance(df_sugerencias, pd.DataFrame):
        raise TypeError("df_sugerencias must be a pandas DataFrame")
    if df_sugerencias.empty:
        out = df_sugerencias.copy()
        out[score_col] = pd.Series(dtype="float")
        return out

    for required in (ticker_col, ingresos_col, ratios_col, deuda_col):
        if required not in df_sugerencias.columns:
            raise KeyError(f"Missing required column: {required!r}")

    out = df_sugerencias.copy()

    ingresos_points = out[ingresos_col].map(score_from_suggestion)
    ratios_points = out[ratios_col].map(score_from_suggestion)
    deuda_points = out[deuda_col].map(score_from_suggestion)

    out[score_col] = ingresos_points + ratios_points + deuda_points
    return out


def calcular_score_total(df_ratios: pd.DataFrame, df_ingresos: pd.DataFrame, df_deuda: pd.DataFrame) -> pd.DataFrame:
    """Une sugerencias fundamentales y calcula un score total + recomendacion final.

    Inputs esperados (por ticker):
    - df_ratios: columna "Sugerencia_ratiosfinancieros"
    - df_ingresos: columna "Sugerencia_ingresosyganancias"
    - df_deuda: columna "Sugerencia_deuda"

    Reglas de puntos:
    - Buy=+3, Hold=+2, Neutral=+1, Sell=-1

    Recomendacion_Final:
    - Score_Total >= 6 -> "BUY"
    - Score_Total 3..5 -> "HOLD"
    - Score_Total <= 2 -> "SELL"
    """

    for name, df in [("df_ratios", df_ratios), ("df_ingresos", df_ingresos), ("df_deuda", df_deuda)]:
        if df is None or not isinstance(df, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame")
        if "Ticker" not in df.columns:
            raise KeyError(f"{name} is missing required column 'Ticker'")

    if "Sugerencia_ratiosfinancieros" not in df_ratios.columns:
        raise KeyError("df_ratios is missing required column 'Sugerencia_ratiosfinancieros'")
    if "Sugerencia_ingresosyganancias" not in df_ingresos.columns:
        raise KeyError("df_ingresos is missing required column 'Sugerencia_ingresosyganancias'")
    if "Sugerencia_deuda" not in df_deuda.columns:
        raise KeyError("df_deuda is missing required column 'Sugerencia_deuda'")

    r = df_ratios[["Ticker", "Sugerencia_ratiosfinancieros"]].drop_duplicates(subset=["Ticker"]).copy()
    i = df_ingresos[["Ticker", "Sugerencia_ingresosyganancias"]].drop_duplicates(subset=["Ticker"]).copy()
    d = df_deuda[["Ticker", "Sugerencia_deuda"]].drop_duplicates(subset=["Ticker"]).copy()

    out = r.merge(i, on="Ticker", how="outer").merge(d, on="Ticker", how="outer")

    out["Score_Ratios"] = out["Sugerencia_ratiosfinancieros"].map(score_from_suggestion)
    out["Score_Ingresos"] = out["Sugerencia_ingresosyganancias"].map(score_from_suggestion)
    out["Score_Deuda"] = out["Sugerencia_deuda"].map(score_from_suggestion)
    out["Score_Total"] = out["Score_Ratios"] + out["Score_Ingresos"] + out["Score_Deuda"]

    def _final_reco(score: object) -> str:
        try:
            s = int(score)
        except Exception:
            return "SELL"
        if s >= 6:
            return "BUY"
        if 3 <= s <= 5:
            return "HOLD"
        return "SELL"

    out["Recomendacion_Final"] = out["Score_Total"].map(_final_reco)

    return out.sort_values(by="Score_Total", ascending=False, kind="mergesort").reset_index(drop=True)


def _safe_lower(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if not isinstance(value, str):
        return None
    s = value.strip()
    if not s:
        return None
    return s.lower()


def _build_base_tickers(*dfs: pd.DataFrame | None, ticker_col: str = "Ticker") -> pd.DataFrame:
    tickers: set[str] = set()
    for df in dfs:
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            continue
        if ticker_col not in df.columns:
            continue
        for t in df[ticker_col].astype(str).tolist():
            s = str(t).strip()
            if s:
                tickers.add(s)
    return pd.DataFrame({ticker_col: sorted(tickers)})


def _merge_one(
    base: pd.DataFrame,
    df: pd.DataFrame | None,
    *,
    columns: list[str],
    ticker_col: str = "Ticker",
) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return base
    if ticker_col not in df.columns:
        return base

    keep = [ticker_col] + [c for c in columns if c in df.columns]
    if keep == [ticker_col]:
        return base

    tmp = df[keep].drop_duplicates(subset=[ticker_col]).copy()
    return base.merge(tmp, on=ticker_col, how="left")


def _score_fundamental_pro(suggestion: object) -> float:
    s = _safe_lower(suggestion)
    if s == "buy":
        return 2.0
    if s == "hold":
        return 1.0
    if s == "neutral":
        return 0.5
    if s == "sell":
        return 0.0
    return 0.0


def _score_tecnico_from_row(reco: object, trend: object) -> float:
    reco_s = _safe_lower(reco)
    if reco_s is not None:
        if reco_s in ("compra fuerte", "compra"):
            return 1.0
        if reco_s == "mantener":
            return 0.5
        if reco_s in ("venta", "venta fuerte"):
            return 0.0
        return 0.0

    trend_s = _safe_lower(trend)
    if trend_s == "alcista":
        return 1.0
    if trend_s == "indeterminada":
        return 0.5
    if trend_s == "bajista":
        return 0.0
    return 0.0


def _is_bullish_signal(reco: object, trend: object) -> bool:
    reco_s = _safe_lower(reco)
    if reco_s in ("compra fuerte", "compra"):
        return True
    if reco_s is not None:
        return False
    trend_s = _safe_lower(trend)
    return trend_s == "alcista"


def calcular_score_pro(
    df_ratios: pd.DataFrame | None,
    df_ingresos: pd.DataFrame | None,
    df_deuda: pd.DataFrame | None,
    df_tecnico_diario: pd.DataFrame | None,
    df_tecnico_4h: pd.DataFrame | None,
    df_tecnico_1h: pd.DataFrame | None,
    *,
    ticker_col: str = "Ticker",
) -> pd.DataFrame:
    """Calcula un score final pro (0..10) combinando fundamental + tecnico.

    Maneja faltantes: si falta una fuente, sus componentes puntuan 0 sin romper.
    Devuelve un DataFrame ordenado por `Score_Pro` descendente.
    """

    base = _build_base_tickers(
        df_ratios,
        df_ingresos,
        df_deuda,
        df_tecnico_diario,
        df_tecnico_4h,
        df_tecnico_1h,
        ticker_col=ticker_col,
    )

    out = base
    out = _merge_one(out, df_ratios, columns=["Sugerencia_ratiosfinancieros"], ticker_col=ticker_col)
    out = _merge_one(out, df_ingresos, columns=["Sugerencia_ingresosyganancias"], ticker_col=ticker_col)
    out = _merge_one(out, df_deuda, columns=["Sugerencia_deuda"], ticker_col=ticker_col)

    out = _merge_one(out, df_tecnico_diario, columns=["Recomendacion", "Tendencia"], ticker_col=ticker_col)
    out = out.rename(
        columns={
            "Recomendacion": "Recomendacion_Diaria",
            "Tendencia": "Tendencia_Diaria",
        }
    )

    out = _merge_one(out, df_tecnico_4h, columns=["Recomendacion", "Tendencia"], ticker_col=ticker_col)
    out = out.rename(
        columns={
            "Recomendacion": "Recomendacion_4H",
            "Tendencia": "Tendencia_4H",
        }
    )

    out = _merge_one(out, df_tecnico_1h, columns=["Recomendacion", "Tendencia"], ticker_col=ticker_col)
    out = out.rename(
        columns={
            "Recomendacion": "Recomendacion_1H",
            "Tendencia": "Tendencia_1H",
        }
    )

    out["Score_Fundamental"] = (
        out.get("Sugerencia_ingresosyganancias", pd.Series([None] * len(out))).map(_score_fundamental_pro)
        + out.get("Sugerencia_ratiosfinancieros", pd.Series([None] * len(out))).map(_score_fundamental_pro)
        + out.get("Sugerencia_deuda", pd.Series([None] * len(out))).map(_score_fundamental_pro)
    )

    out["Score_Tecnico_Diario"] = out.apply(
        lambda r: _score_tecnico_from_row(r.get("Recomendacion_Diaria"), r.get("Tendencia_Diaria")),
        axis=1,
    )
    out["Score_Tecnico_4H"] = out.apply(
        lambda r: _score_tecnico_from_row(r.get("Recomendacion_4H"), r.get("Tendencia_4H")),
        axis=1,
    )
    out["Score_Tecnico_1H"] = out.apply(
        lambda r: _score_tecnico_from_row(r.get("Recomendacion_1H"), r.get("Tendencia_1H")),
        axis=1,
    )

    out["Score_Tecnico"] = out["Score_Tecnico_Diario"] + out["Score_Tecnico_4H"] + out["Score_Tecnico_1H"]

    bullish_daily = out.apply(
        lambda r: _is_bullish_signal(r.get("Recomendacion_Diaria"), r.get("Tendencia_Diaria")),
        axis=1,
    )
    bullish_4h = out.apply(
        lambda r: _is_bullish_signal(r.get("Recomendacion_4H"), r.get("Tendencia_4H")),
        axis=1,
    )
    bullish_1h = out.apply(
        lambda r: _is_bullish_signal(r.get("Recomendacion_1H"), r.get("Tendencia_1H")),
        axis=1,
    )
    bullish_count = bullish_daily.astype(int) + bullish_4h.astype(int) + bullish_1h.astype(int)

    out["Bonus_Alineacion"] = bullish_count.map(lambda n: 1.0 if n >= 3 else 0.5 if n == 2 else 0.0)

    out["Score_Pro"] = (out["Score_Fundamental"] + out["Score_Tecnico"] + out["Bonus_Alineacion"]).clip(0.0, 10.0)
    out["Score_Pro"] = out["Score_Pro"].round(1)

    def _reco_pro(score: object) -> str:
        try:
            s = float(score)
        except Exception:
            return "Descartar"
        if s >= 8.0:
            return "Compra fuerte"
        if s >= 6.0:
            return "Compra"
        if s >= 4.0:
            return "Vigilar"
        if s >= 2.0:
            return "Débil"
        return "Descartar"

    out["Recomendacion_Final_Pro"] = out["Score_Pro"].map(_reco_pro)

    return out.sort_values(by="Score_Pro", ascending=False, kind="mergesort").reset_index(drop=True)


__all__ = [
    "SUGGESTION_TO_POINTS",
    "calcular_score_fundamental",
    "calcular_score_pro",
    "calcular_score_total",
    "combinar_sugerencias_fundamentales",
    "score_from_suggestion",
]
