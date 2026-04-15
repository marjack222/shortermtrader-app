from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
import yfinance as yf


class MarketDataError(RuntimeError):
    """Raised when yfinance data retrieval fails or returns no usable data."""


@dataclass(frozen=True)
class StatementResult:
    """Container for financial statement data.

    yfinance typically returns statements as a DataFrame where:
    - rows are line items (e.g., "Total Revenue")
    - columns are periods (datetime-like)
    """

    ticker: str
    frequency: Literal["annual", "quarterly"]
    data: pd.DataFrame


def _normalize_ticker(ticker: str) -> str:
    if not isinstance(ticker, str):
        raise TypeError("ticker must be a str")
    normalized = ticker.strip()
    if not normalized:
        raise ValueError("ticker must be a non-empty string")
    return normalized


def _get_ticker(ticker: str) -> yf.Ticker:
    normalized = _normalize_ticker(ticker)
    try:
        return yf.Ticker(normalized)
    except Exception as exc:  # pragma: no cover - depends on yfinance internals
        raise MarketDataError(f"Failed to initialize yfinance Ticker for {normalized!r}") from exc


def _require_non_empty_df(df: Any, *, ticker: str, what: str) -> pd.DataFrame:
    if df is None:
        raise MarketDataError(f"{what} is None for ticker={ticker!r}")
    if not isinstance(df, pd.DataFrame):
        raise MarketDataError(f"{what} is not a DataFrame for ticker={ticker!r}: {type(df).__name__}")
    if df.empty:
        raise MarketDataError(f"{what} is empty for ticker={ticker!r}")
    return df


def get_ticker_info(ticker: str) -> dict[str, Any]:
    """Return yfinance .info dict for a ticker.

    Notes:
    - yfinance may return a large dict; callers should pick only needed fields.
    - This function raises MarketDataError if the info is missing/empty.
    """

    t = _get_ticker(ticker)
    normalized = _normalize_ticker(ticker)
    try:
        info = t.info
    except Exception as exc:
        raise MarketDataError(f"Failed to fetch ticker info for {normalized!r}") from exc

    if not isinstance(info, dict) or not info:
        raise MarketDataError(f"Ticker info is empty/unavailable for {normalized!r}")
    return info


def get_history(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """Return OHLCV history for a ticker as a DataFrame.

    Args:
        ticker: e.g. "AAPL"
        period: yfinance period string, e.g. "1y", "6mo", "7d"
        interval: yfinance interval string, e.g. "1d", "1h", "4h"
    """

    t = _get_ticker(ticker)
    normalized = _normalize_ticker(ticker)
    try:
        df = t.history(period=period, interval=interval)
    except Exception as exc:
        raise MarketDataError(
            f"Failed to fetch history for {normalized!r} (period={period!r}, interval={interval!r})"
        ) from exc

    return _require_non_empty_df(df, ticker=normalized, what="history")


def _get_statement_df(
    ticker: str,
    *,
    frequency: Literal["annual", "quarterly"],
    attr_candidates: tuple[str, ...],
) -> pd.DataFrame:
    t = _get_ticker(ticker)
    normalized = _normalize_ticker(ticker)

    last_exc: Exception | None = None
    for attr in attr_candidates:
        try:
            value = getattr(t, attr)
        except Exception as exc:
            last_exc = exc
            continue

        # Some yfinance attrs may resolve to None; also support callables defensively.
        if callable(value):
            try:
                value = value()
            except Exception as exc:  # pragma: no cover
                last_exc = exc
                continue

        try:
            return _require_non_empty_df(value, ticker=normalized, what=f"{attr} ({frequency})")
        except MarketDataError as exc:
            # Try other attribute names before giving up.
            last_exc = exc
            continue

    if last_exc is not None:
        raise MarketDataError(
            f"Failed to fetch {frequency} statement for {normalized!r} using {list(attr_candidates)!r}"
        ) from last_exc
    raise MarketDataError(f"Failed to fetch {frequency} statement for {normalized!r}")


def get_income_statement(ticker: str, frequency: Literal["annual", "quarterly"] = "annual") -> StatementResult:
    """Return the income statement as provided by yfinance."""

    candidates = ("income_stmt", "financials") if frequency == "annual" else ("quarterly_income_stmt", "quarterly_financials")
    df = _get_statement_df(ticker, frequency=frequency, attr_candidates=candidates)
    return StatementResult(ticker=_normalize_ticker(ticker), frequency=frequency, data=df)


def get_balance_sheet(ticker: str, frequency: Literal["annual", "quarterly"] = "annual") -> StatementResult:
    """Return the balance sheet as provided by yfinance."""

    candidates = ("balance_sheet", "balancesheet") if frequency == "annual" else ("quarterly_balance_sheet", "quarterly_balancesheet")
    df = _get_statement_df(ticker, frequency=frequency, attr_candidates=candidates)
    return StatementResult(ticker=_normalize_ticker(ticker), frequency=frequency, data=df)


def get_cashflow(ticker: str, frequency: Literal["annual", "quarterly"] = "annual") -> StatementResult:
    """Return the cashflow statement as provided by yfinance."""

    candidates = ("cashflow",) if frequency == "annual" else ("quarterly_cashflow",)
    df = _get_statement_df(ticker, frequency=frequency, attr_candidates=candidates)
    return StatementResult(ticker=_normalize_ticker(ticker), frequency=frequency, data=df)


__all__ = [
    "MarketDataError",
    "StatementResult",
    "get_balance_sheet",
    "get_cashflow",
    "get_history",
    "get_income_statement",
    "get_ticker_info",
]
