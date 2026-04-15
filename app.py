from __future__ import annotations

import streamlit as st

from analysis.fundamental import (
    analizar_deuda,
    analizar_ingresos_y_ganancias,
    analizar_ratios_financieros,
)
from services.exporters import exportar_excel_en_memoria
from analysis.technical import (
    analizar_tecnico_1h,
    analizar_tecnico_4h,
    analizar_tecnico_diario,
)
from analysis.scoring import calcular_score_pro


def _parse_tickers(text: str) -> list[str]:
    if not text:
        return []
    tickers: list[str] = []
    for part in text.split(","):
        t = part.strip().upper()
        if not t:
            continue
        tickers.append(t)

    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for t in tickers:
        if t in seen:
            continue
        seen.add(t)
        unique.append(t)
    return unique


st.set_page_config(page_title="Analisis Fundamental y Tecnico", layout="wide")
st.title("Analisis Fundamental y Tecnico de Acciones")

tickers_input = st.text_input("Ingresa uno o mas tickers separados por coma (ej: AAPL, MSFT, TSLA):")
tickers = _parse_tickers(tickers_input)

st.sidebar.title("Opciones de analisis")
do_ratios = st.sidebar.checkbox("Ratios financieros", value=True)
do_ingresos = st.sidebar.checkbox("Ingresos y ganancias")
do_deuda = st.sidebar.checkbox("Deuda")
do_tec_d = st.sidebar.checkbox("Tecnico diario")
do_tec_4h = st.sidebar.checkbox("Tecnico 4H")
do_tec_1h = st.sidebar.checkbox("Tecnico 1H")

run = st.button("Analizar")

if run and not tickers:
    st.warning("Ingresa al menos un ticker valido.")

if run and tickers:
    try:
        with st.spinner("Analizando..."):
            df_ratios = analizar_ratios_financieros(tickers) if do_ratios else None
            df_ingresos = analizar_ingresos_y_ganancias(tickers) if do_ingresos else None
            df_deuda = analizar_deuda(tickers) if do_deuda else None

            df_tecnico_diario = analizar_tecnico_diario(tickers) if do_tec_d else None
            df_tecnico_4h = analizar_tecnico_4h(tickers) if do_tec_4h else None
            df_tecnico_1h = analizar_tecnico_1h(tickers) if do_tec_1h else None

            if any(
                df is not None and not df.empty
                for df in (df_ratios, df_ingresos, df_deuda, df_tecnico_diario, df_tecnico_4h, df_tecnico_1h)
            ):
                df_score_pro = calcular_score_pro(
                    df_ratios,
                    df_ingresos,
                    df_deuda,
                    df_tecnico_diario,
                    df_tecnico_4h,
                    df_tecnico_1h,
                ).sort_values(by="Score_Pro", ascending=False, kind="mergesort")

                total_tickers = int(df_score_pro["Ticker"].nunique()) if "Ticker" in df_score_pro.columns else 0
                best_ticker = (
                    str(df_score_pro.iloc[0]["Ticker"])
                    if not df_score_pro.empty and "Ticker" in df_score_pro.columns
                    else "-"
                )
                avg_score = (
                    float(df_score_pro["Score_Pro"].mean())
                    if "Score_Pro" in df_score_pro.columns and not df_score_pro.empty
                    else 0.0
                )
                oportunidades_compra = (
                    int(
                        df_score_pro["Recomendacion_Final_Pro"]
                        .isin(["Compra fuerte", "Compra"])
                        .sum()
                    )
                    if "Recomendacion_Final_Pro" in df_score_pro.columns
                    else 0
                )

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Tickers analizados", total_tickers)
                c2.metric("Mejor ticker", best_ticker)
                c3.metric("Promedio Score_Pro", f"{avg_score:.1f}")
                c4.metric("Oportunidades (Compra)", oportunidades_compra)

                st.subheader("\U0001F3C6 Ranking Pro de Oportunidades")
                cols = [
                    "Ticker",
                    "Score_Pro",
                    "Recomendacion_Final_Pro",
                    "Score_Fundamental",
                    "Score_Tecnico",
                    "Bonus_Alineacion",
                ]
                df_rank = df_score_pro[cols].copy()

                def _color_reco(val: object) -> str:
                    v = str(val) if val is not None else ""
                    mapping = {
                        "Compra fuerte": "#0b5d1e",  # verde fuerte
                        "Compra": "#7adf8b",  # verde suave
                        "Vigilar": "#ffd54f",  # amarillo
                        "Débil": "#ff9800",  # naranja
                        "Descartar": "#d32f2f",  # rojo
                    }
                    bg = mapping.get(v, "")
                    if not bg:
                        return ""
                    fg = "white" if v in ("Compra fuerte", "Descartar", "Débil") else "black"
                    return f"background-color: {bg}; color: {fg}; font-weight: 600;"

                def _color_score(val: object) -> str:
                    try:
                        s = float(val)
                    except Exception:
                        return ""
                    if s >= 8:
                        bg, fg = "#0b5d1e", "white"
                    elif s >= 6:
                        bg, fg = "#7adf8b", "black"
                    elif s >= 4:
                        bg, fg = "#ffd54f", "black"
                    elif s >= 2:
                        bg, fg = "#ff9800", "black"
                    else:
                        bg, fg = "#d32f2f", "white"
                    return f"background-color: {bg}; color: {fg}; font-weight: 600;"

                styler = (
                    df_rank.style.applymap(_color_score, subset=["Score_Pro"])
                    .applymap(_color_reco, subset=["Recomendacion_Final_Pro"])
                    .format(
                        {
                            "Score_Pro": "{:.1f}",
                            "Score_Fundamental": "{:.1f}",
                            "Score_Tecnico": "{:.1f}",
                            "Bonus_Alineacion": "{:.1f}",
                        }
                    )
                )

                st.dataframe(styler, use_container_width=True)

                excel_file = exportar_excel_en_memoria(
                    {
                        "Ranking Pro": df_score_pro,
                        "Ratios": df_ratios,
                        "Ingresos": df_ingresos,
                        "Deuda": df_deuda,
                        "Tecnico Diario": df_tecnico_diario,
                        "Tecnico 4H": df_tecnico_4h,
                        "Tecnico 1H": df_tecnico_1h,
                    }
                )
                st.download_button(
                    label="Descargar Excel",
                    data=excel_file,
                    file_name="analisis_pro_acciones.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

            if do_ratios:
                st.subheader("Ratios financieros")
                st.dataframe(df_ratios, use_container_width=True)

            if do_ingresos:
                st.subheader("Ingresos y ganancias")
                st.dataframe(df_ingresos, use_container_width=True)

            if do_deuda:
                st.subheader("Analisis de deuda")
                st.dataframe(df_deuda, use_container_width=True)

            if do_tec_d:
                st.subheader("Analisis tecnico diario")
                st.dataframe(df_tecnico_diario, use_container_width=True)

            if do_tec_4h:
                st.subheader("Analisis tecnico 4 horas")
                st.dataframe(df_tecnico_4h, use_container_width=True)

            if do_tec_1h:
                st.subheader("Analisis tecnico 1 hora")
                st.dataframe(df_tecnico_1h, use_container_width=True)
    except Exception as exc:
        st.error("Ocurrio un error durante el analisis.")
        st.exception(exc)

st.markdown("---")
st.caption("Esta app usa modulos de `analysis/*` y datos via `services/market_data.py`.")
