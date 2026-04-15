from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import ta

from services.market_data import MarketDataError, get_history


def _normalize_tickers(tickers: Iterable[str]) -> list[str]:
    if tickers is None:
        raise TypeError("tickers must be an iterable of str, got None")
    normalized: list[str] = []
    for t in tickers:
        if not isinstance(t, str):
            raise TypeError(f"ticker must be str, got {type(t).__name__}")
        s = t.strip()
        if not s:
            continue
        normalized.append(s)
    return normalized


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    # Wilder's RSI approximation via EMA (alpha = 1/window).
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def macd(
    series: pd.Series, *, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, signal)
    diff = macd_line - signal_line
    return macd_line, signal_line, diff


def calculate_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """Add indicators columns to an OHLCV DataFrame (expects 'Close')."""

    if data is None or not isinstance(data, pd.DataFrame) or data.empty:
        return pd.DataFrame()
    if "Close" not in data.columns:
        return pd.DataFrame()

    df = data.copy()
    close = pd.to_numeric(df["Close"], errors="coerce").astype(float)

    df["SMA_20"] = sma(close, 20)
    df["SMA_50"] = sma(close, 50)
    # Use `ta` to match the notebook's indicator calculations.
    df["RSI"] = ta.momentum.rsi(close, window=14)
    df["MACD"] = ta.trend.macd(close)
    df["MACD_Signal"] = ta.trend.macd_signal(close)
    df["MACD_Diff"] = ta.trend.macd_diff(close)

    return df


def identify_trend(data: pd.DataFrame) -> str:
    """Trend based on SMA20 vs SMA50, matching the notebook logic."""

    if data is None or not isinstance(data, pd.DataFrame) or data.empty:
        return "Indeterminada"
    if "SMA_20" not in data.columns or "SMA_50" not in data.columns:
        return "Indeterminada"

    last = data.iloc[-1]
    if pd.notna(last["SMA_20"]) and pd.notna(last["SMA_50"]):
        if last["SMA_20"] > last["SMA_50"]:
            return "Alcista"
        if last["SMA_20"] < last["SMA_50"]:
            return "Bajista"
    return "Indeterminada"


def analyze_indicators(data: pd.DataFrame) -> str:
    """Return a technical recommendation using the notebook aggregation logic."""

    required = ["RSI", "MACD", "MACD_Signal", "SMA_20", "SMA_50"]
    if data is None or not isinstance(data, pd.DataFrame) or data.empty or not all(c in data.columns for c in required):
        return "Datos insuficientes para el analisis tecnico"

    recommendations: list[str] = []
    last = data.iloc[-1]

    if pd.notna(last["RSI"]):
        if last["RSI"] < 30:
            recommendations.append("compra fuerte")
        elif last["RSI"] > 70:
            recommendations.append("venta fuerte")
        else:
            recommendations.append("mantener")
    else:
        recommendations.append("Datos RSI no disponibles")

    if pd.notna(last["MACD"]) and pd.notna(last["MACD_Signal"]):
        if last["MACD"] > last["MACD_Signal"]:
            recommendations.append("compra")
        else:
            recommendations.append("venta")
    else:
        recommendations.append("Datos MACD no disponibles")

    if pd.notna(last["SMA_20"]) and pd.notna(last["SMA_50"]):
        if last["SMA_20"] > last["SMA_50"]:
            recommendations.append("compra")
        else:
            recommendations.append("venta")
    else:
        recommendations.append("Datos SMA no disponibles")

    buy_signals = recommendations.count("compra") + recommendations.count("compra fuerte")
    sell_signals = recommendations.count("venta") + recommendations.count("venta fuerte")
    neutral_signals = recommendations.count("mantener")
    data_not_available_signals = (
        recommendations.count("Datos RSI no disponibles")
        + recommendations.count("Datos MACD no disponibles")
        + recommendations.count("Datos SMA no disponibles")
    )

    if buy_signals > sell_signals:
        if "compra fuerte" in recommendations:
            return "compra fuerte"
        return "compra"
    if sell_signals > buy_signals:
        if "venta fuerte" in recommendations:
            return "venta fuerte"
        return "venta"
    if neutral_signals > 0 and buy_signals == sell_signals:
        return "mantener"
    if data_not_available_signals > 0:
        return "Datos insuficientes para un analisis completo"
    return "indeterminada"


def _analyze_timeframe(
    tickers: Iterable[str], *, period: str, interval: str
) -> pd.DataFrame:
    tickers_list = _normalize_tickers(tickers)

    rows: list[dict[str, object]] = []
    for ticker in tickers_list:
        try:
            history = get_history(ticker, period=period, interval=interval)
        except MarketDataError:
            history = pd.DataFrame()

        if history.empty:
            rows.append(
                {
                    "Ticker": ticker,
                    "Timestamp": None,
                    "Close": np.nan,
                    "SMA_20": np.nan,
                    "SMA_50": np.nan,
                    "RSI": np.nan,
                    "MACD": np.nan,
                    "MACD_Signal": np.nan,
                    "Tendencia": "Indeterminada",
                    "Recomendacion": "Datos insuficientes",
                }
            )
            continue

        with_indicators = calculate_technical_indicators(history)
        if with_indicators.empty:
            rows.append(
                {
                    "Ticker": ticker,
                    "Timestamp": history.index[-1] if len(history.index) else None,
                    "Close": float(history["Close"].iloc[-1]) if "Close" in history.columns and len(history) else np.nan,
                    "SMA_20": np.nan,
                    "SMA_50": np.nan,
                    "RSI": np.nan,
                    "MACD": np.nan,
                    "MACD_Signal": np.nan,
                    "Tendencia": "Indeterminada",
                    "Recomendacion": "Datos insuficientes",
                }
            )
            continue

        last = with_indicators.iloc[-1]
        rows.append(
            {
                "Ticker": ticker,
                "Timestamp": with_indicators.index[-1],
                "Close": float(last.get("Close", np.nan)),
                "SMA_20": float(last.get("SMA_20", np.nan)) if pd.notna(last.get("SMA_20", np.nan)) else np.nan,
                "SMA_50": float(last.get("SMA_50", np.nan)) if pd.notna(last.get("SMA_50", np.nan)) else np.nan,
                "RSI": float(last.get("RSI", np.nan)) if pd.notna(last.get("RSI", np.nan)) else np.nan,
                "MACD": float(last.get("MACD", np.nan)) if pd.notna(last.get("MACD", np.nan)) else np.nan,
                "MACD_Signal": float(last.get("MACD_Signal", np.nan))
                if pd.notna(last.get("MACD_Signal", np.nan))
                else np.nan,
                "Tendencia": identify_trend(with_indicators),
                "Recomendacion": analyze_indicators(with_indicators),
            }
        )

    return pd.DataFrame(rows)


def analizar_tecnico_diario(tickers: Iterable[str]) -> pd.DataFrame:
    """Analisis tecnico diario (1d) para tickers."""

    return _analyze_timeframe(tickers, period="1y", interval="1d")


def analizar_tecnico_4h(tickers: Iterable[str]) -> pd.DataFrame:
    """Analisis tecnico 4H para tickers."""

    return _analyze_timeframe(tickers, period="6mo", interval="4h")


def analizar_tecnico_1h(tickers: Iterable[str]) -> pd.DataFrame:
    """Analisis tecnico 1H para tickers."""

    return _analyze_timeframe(tickers, period="1mo", interval="1h")


__all__ = [
    "analizar_tecnico_diario",
    "analizar_tecnico_4h",
    "analizar_tecnico_1h",
    "analyze_indicators",
    "calculate_technical_indicators",
    "ema",
    "identify_trend",
    "macd",
    "rsi",
    "sma",
]
