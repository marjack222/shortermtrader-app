from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from services.market_data import (
    MarketDataError,
    get_balance_sheet,
    get_cashflow,
    get_income_statement,
    get_ticker_info,
)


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


# -------------------------
# Ratios financieros
# -------------------------


def interpret_ratios(pe_ratio: float, pb_ratio: float, ps_ratio: float) -> dict[str, str]:
    """Interpret P/E, P/B and P/S ratios using the notebook thresholds."""

    interpretation: dict[str, str] = {}

    if pd.notna(pe_ratio):
        if pe_ratio < 15:
            interpretation["P/E Ratio"] = "Undervalued"
        elif 15 <= pe_ratio <= 25:
            interpretation["P/E Ratio"] = "Fairly valued"
        else:
            interpretation["P/E Ratio"] = "Overvalued"
    else:
        interpretation["P/E Ratio"] = "Not Available"

    if pd.notna(pb_ratio):
        if pb_ratio < 1:
            interpretation["P/B Ratio"] = "Undervalued"
        elif 1 <= pb_ratio <= 3:
            interpretation["P/B Ratio"] = "Fairly valued"
        else:
            interpretation["P/B Ratio"] = "Overvalued"
    else:
        interpretation["P/B Ratio"] = "Not Available"

    if pd.notna(ps_ratio):
        if ps_ratio < 1:
            interpretation["P/S Ratio"] = "Undervalued"
        elif 1 <= ps_ratio <= 2:
            interpretation["P/S Ratio"] = "Fairly valued"
        else:
            interpretation["P/S Ratio"] = "Overvalued"
    else:
        interpretation["P/S Ratio"] = "Not Available"

    return interpretation


def _suggestion_from_ratio_interpretations(pe: str, pb: str, ps: str) -> str:
    # Notebook logic (analyze_ratios)
    if pe == "Undervalued" and pb == "Undervalued" and ps == "Undervalued":
        return "Buy"
    if pe == "Fairly valued" and pb == "Fairly valued" and ps == "Fairly valued":
        return "Hold"
    if pe == "Overvalued" and pb == "Overvalued" and ps == "Overvalued":
        return "Sell"
    return "Neutral"


def analizar_ratios_financieros(tickers: Iterable[str]) -> pd.DataFrame:
    """Analiza ratios financieros para una lista de tickers usando yfinance.

    Devuelve un DataFrame por ticker con:
    - ratios crudos (PERatio, PriceToBookRatio, PriceToSalesRatioTTM)
    - interpretación (P/E Ratio, P/B Ratio, P/S Ratio)
    - sugerencia (Sugerencia_ratiosfinancieros)
    """

    tickers_list = _normalize_tickers(tickers)

    rows: list[dict[str, object]] = []
    for ticker in tickers_list:
        try:
            info = get_ticker_info(ticker)
        except MarketDataError:
            info = {}

        pe_ratio = info.get("trailingPE", np.nan)
        pb_ratio = info.get("priceToBook", np.nan)
        ps_ratio = info.get("priceToSalesTrailing12Months", np.nan)

        interp = interpret_ratios(pe_ratio, pb_ratio, ps_ratio)
        suggestion = _suggestion_from_ratio_interpretations(
            interp["P/E Ratio"], interp["P/B Ratio"], interp["P/S Ratio"]
        )

        rows.append(
            {
                "Ticker": ticker,
                "PERatio": pe_ratio,
                "PriceToBookRatio": pb_ratio,
                "PriceToSalesRatioTTM": ps_ratio,
                "P/E Ratio": interp["P/E Ratio"],
                "P/B Ratio": interp["P/B Ratio"],
                "P/S Ratio": interp["P/S Ratio"],
                "Sugerencia_ratiosfinancieros": suggestion,
            }
        )

    return pd.DataFrame(rows)


# -------------------------
# Ingresos y ganancias
# -------------------------


def calculate_growth(current_value: float, previous_value: float) -> float:
    """Notebook logic: avoid division by zero by returning 0 when previous==0."""

    if previous_value == 0:
        return 0
    return (current_value - previous_value) / previous_value


def interpret_growth(revenue_growth: float, net_income_growth: float) -> dict[str, str]:
    """Interpret growth rates using the notebook thresholds."""

    interpretation: dict[str, str] = {}

    if revenue_growth > 0.15:
        interpretation["Revenue Growth"] = "Strong growth"
    elif 0.05 <= revenue_growth <= 0.15:
        interpretation["Revenue Growth"] = "Moderate growth"
    else:
        interpretation["Revenue Growth"] = "Weak growth"

    if net_income_growth > 0.15:
        interpretation["Net Income Growth"] = "Strong growth"
    elif 0.05 <= net_income_growth <= 0.15:
        interpretation["Net Income Growth"] = "Moderate growth"
    else:
        interpretation["Net Income Growth"] = "Weak growth"

    return interpretation


def _suggestion_from_growth_interpretations(revenue_growth: str, net_income_growth: str) -> str:
    # Notebook logic (analyze_growth)
    if revenue_growth == "Strong growth" and net_income_growth == "Strong growth":
        return "Buy"
    if revenue_growth == "Moderate growth" and net_income_growth == "Moderate growth":
        return "Hold"
    if revenue_growth == "Weak growth" and net_income_growth == "Weak growth":
        return "Sell"
    return "Neutral"


def analizar_ingresos_y_ganancias(tickers: Iterable[str]) -> pd.DataFrame:
    """Analiza ingresos y ganancias para una lista de tickers usando yfinance.

    Conserva la lógica del notebook:
    - toma 2 períodos del income statement (último y previo)
    - calcula growth (devuelve 0 si previous==0)
    - interpreta growth con thresholds
    - sugiere Buy/Hold/Sell/Neutral según interpretación
    """

    tickers_list = _normalize_tickers(tickers)

    rows: list[dict[str, object]] = []
    for ticker in tickers_list:
        try:
            stmt = get_income_statement(ticker, frequency="annual").data
        except MarketDataError:
            stmt = pd.DataFrame()

        if stmt.empty or len(stmt.columns) <= 1:
            rows.append(
                {
                    "Ticker": ticker,
                    "netIncome": np.nan,
                    "netIncome_prev": np.nan,
                    "totalRevenue": np.nan,
                    "totalRevenue_prev": np.nan,
                    "Revenue Growth Rate": np.nan,
                    "Net Income Growth Rate": np.nan,
                    "Revenue Growth": "Not Available",
                    "Net Income Growth": "Not Available",
                    "Sugerencia_ingresosyganancias": None,
                }
            )
            continue

        last = stmt.iloc[:, 0]
        prev = stmt.iloc[:, 1]

        net_income = last.get("Net Income", np.nan)
        net_income_prev = prev.get("Net Income", np.nan)
        total_revenue = last.get("Total Revenue", np.nan)
        total_revenue_prev = prev.get("Total Revenue", np.nan)

        revenue_growth_rate = calculate_growth(float(total_revenue), float(total_revenue_prev))
        net_income_growth_rate = calculate_growth(float(net_income), float(net_income_prev))

        interp = interpret_growth(revenue_growth_rate, net_income_growth_rate)
        suggestion = _suggestion_from_growth_interpretations(
            interp["Revenue Growth"], interp["Net Income Growth"]
        )

        rows.append(
            {
                "Ticker": ticker,
                "netIncome": net_income,
                "netIncome_prev": net_income_prev,
                "totalRevenue": total_revenue,
                "totalRevenue_prev": total_revenue_prev,
                "Revenue Growth Rate": revenue_growth_rate,
                "Net Income Growth Rate": net_income_growth_rate,
                "Revenue Growth": interp["Revenue Growth"],
                "Net Income Growth": interp["Net Income Growth"],
                "Sugerencia_ingresosyganancias": suggestion,
            }
        )

    return pd.DataFrame(rows)


# -------------------------
# Deuda
# -------------------------


def _to_numeric(series: pd.Series) -> pd.Series:
    # Notebook logic: coerce and fill NaN with 0.0 before ratios.
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def _suggestion_from_debt_score(score: float) -> str:
    # Notebook logic (analyze_debt)
    if score >= 8:
        return "Buy"
    if 5 <= score <= 7:
        return "Hold"
    return "Sell"


def analizar_deuda(tickers: Iterable[str]) -> pd.DataFrame:
    """Analiza deuda para una lista de tickers usando yfinance.

    Conserva la lógica del notebook:
    - obtiene Long Term Debt / Total Assets / Stockholders Equity (balance sheet trimestral)
    - obtiene Operating Cash Flow (cashflow anual)
    - obtiene Interest Expense (income statement anual)
    - calcula ratios y score inicial=10 con penalizaciones por umbrales
    - agrega sugerencia por score
    """

    tickers_list = _normalize_tickers(tickers)

    raw_rows: list[dict[str, object]] = []
    for ticker in tickers_list:
        try:
            bs_q = get_balance_sheet(ticker, frequency="quarterly").data
            cf_a = get_cashflow(ticker, frequency="annual").data
            is_a = get_income_statement(ticker, frequency="annual").data
        except MarketDataError:
            raw_rows.append(
                {
                    "Ticker": ticker,
                    "data_available": False,
                    "longTermDebt": np.nan,
                    "totalAssets": np.nan,
                    "totalShareholderEquity": np.nan,
                    "operatingCashflow": np.nan,
                    "interestAndDebtExpense": np.nan,
                }
            )
            continue

        if bs_q.empty or cf_a.empty or is_a.empty:
            raw_rows.append(
                {
                    "Ticker": ticker,
                    "data_available": False,
                    "longTermDebt": np.nan,
                    "totalAssets": np.nan,
                    "totalShareholderEquity": np.nan,
                    "operatingCashflow": np.nan,
                    "interestAndDebtExpense": np.nan,
                }
            )
            continue

        bs_last = bs_q.iloc[:, 0]
        cf_last = cf_a.iloc[:, 0]
        is_last = is_a.iloc[:, 0]

        raw_rows.append(
            {
                "Ticker": ticker,
                "data_available": True,
                "longTermDebt": bs_last.get("Long Term Debt", np.nan),
                "totalAssets": bs_last.get("Total Assets", np.nan),
                "totalShareholderEquity": bs_last.get("Stockholders Equity", np.nan),
                "operatingCashflow": cf_last.get("Operating Cash Flow", np.nan),
                "interestAndDebtExpense": is_last.get("Interest Expense", np.nan),
            }
        )

    raw_df = pd.DataFrame(raw_rows)
    if raw_df.empty:
        return raw_df

    processed = raw_df.copy()
    for col in [
        "longTermDebt",
        "totalAssets",
        "totalShareholderEquity",
        "operatingCashflow",
        "interestAndDebtExpense",
    ]:
        processed[col] = _to_numeric(processed[col])

    ratio_rows: list[dict[str, object]] = []
    for _, row in processed.iterrows():
        ticker = row["Ticker"]

        if not bool(row.get("data_available", False)):
            ratio_rows.append(
                {
                    "Ticker": ticker,
                    "debt_to_asset_ratio": np.nan,
                    "debt_to_equity_ratio": np.nan,
                    "interest_coverage_ratio": np.nan,
                    "debt_to_cash_flow_ratio": np.nan,
                    "score": np.nan,
                    "Sugerencia_deuda": None,
                }
            )
            continue

        long_term_debt = row["longTermDebt"]
        total_assets = row["totalAssets"]
        total_equity = row["totalShareholderEquity"]
        operating_cash_flow = row["operatingCashflow"]
        interest_expense = row["interestAndDebtExpense"]

        debt_to_asset_ratio = long_term_debt / total_assets if total_assets != 0 else 0.0
        debt_to_equity_ratio = long_term_debt / total_equity if total_equity != 0 else 0.0

        if interest_expense != 0 and not np.isnan(interest_expense):
            interest_coverage_ratio = operating_cash_flow / interest_expense
        else:
            interest_coverage_ratio = float("inf")

        if operating_cash_flow != 0 and not np.isnan(operating_cash_flow):
            debt_to_cash_flow_ratio = long_term_debt / operating_cash_flow
        else:
            debt_to_cash_flow_ratio = 0.0

        score = 10
        if debt_to_asset_ratio > 0.5:
            score -= 2
        elif debt_to_asset_ratio > 0.3:
            score -= 1

        if debt_to_equity_ratio > 1:
            score -= 2
        elif debt_to_equity_ratio > 0.5:
            score -= 1

        if interest_coverage_ratio < 2:
            score -= 2
        elif interest_coverage_ratio < 5:
            score -= 1

        if debt_to_cash_flow_ratio > 5:
            score -= 2
        elif debt_to_cash_flow_ratio > 3:
            score -= 1

        ratio_rows.append(
            {
                "Ticker": ticker,
                "debt_to_asset_ratio": debt_to_asset_ratio,
                "debt_to_equity_ratio": debt_to_equity_ratio,
                "interest_coverage_ratio": interest_coverage_ratio,
                "debt_to_cash_flow_ratio": debt_to_cash_flow_ratio,
                "score": score,
                "Sugerencia_deuda": _suggestion_from_debt_score(score),
            }
        )

    ratios_df = pd.DataFrame(ratio_rows)

    return raw_df.merge(ratios_df, on="Ticker", how="left")


__all__ = [
    "analizar_deuda",
    "analizar_ingresos_y_ganancias",
    "analizar_ratios_financieros",
    "calculate_growth",
    "interpret_growth",
    "interpret_ratios",
]
