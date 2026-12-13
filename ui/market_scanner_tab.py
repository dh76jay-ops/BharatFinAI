"""Streamlit UI for BharatFinAI's Phase-1 research scanner."""
from __future__ import annotations

from typing import Callable

import pandas as pd
import streamlit as st

from core.scanner_validation_engine import validate_historical_signals, summarize_signal_validation

from core.market_scanner_engine import (
    NIFTY_50_SNAPSHOT_DATE,
    NIFTY_50_SYMBOLS,
    ScannerConfig,
    calculate_risk_position_size,
    scan_universe,
)


def _to_yahoo_symbol(symbol: str) -> str:
    symbol = symbol.strip().upper()
    if symbol.startswith("^") or symbol.endswith((".NS", ".BO")):
        return symbol
    return f"{symbol}.NS"


def _display_number(value, decimals=2):
    if value is None or pd.isna(value):
        return "â€”"
    return round(float(value), decimals)


def render_advanced_market_scanner(get_stock_data: Callable[[str, str], pd.DataFrame]) -> None:
    """Render an advanced scanner without removing BharatFinAI's legacy scanner."""
    st.markdown("### ðŸ§­ Advanced Research Scanner â€” Phase 1")
    st.caption(
        "OHLCV-based market regime, trend, momentum, relative strength, volume, liquidity and ATR metrics. "
        "Scores are transparent engineering heuristicsâ€”not validated return forecasts or buy/sell advice."
    )
    st.info(
        f"Nifty 50 universe is a dated snapshot ({NIFTY_50_SNAPSHOT_DATE}); "
        "index constituents can change. Verify membership against the latest official NSE Indices file after rebalances."
    )

    with st.expander("Universe, history and risk settings", expanded=True):
        universe_mode = st.radio(
            "Stock universe", ["Nifty 50 snapshot", "Custom symbols"], horizontal=True,
            key="adv_scanner_universe_mode",
        )
        if universe_mode == "Nifty 50 snapshot":
            symbols = list(NIFTY_50_SYMBOLS)
            st.caption(f"{len(symbols)} snapshot symbols selected.")
        else:
            custom = st.text_area(
                "Enter NSE symbols separated by commas",
                value="RELIANCE,TCS,INFY,SBIN,HDFCBANK,ICICIBANK",
                height=85, key="adv_scanner_custom_symbols",
            )
            symbols = list(dict.fromkeys(s.strip().upper() for s in custom.split(",") if s.strip()))

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            period = st.selectbox("History", ["1y", "2y", "5y"], index=1, key="adv_scanner_period")
        with c2:
            min_turnover_cr = st.number_input(
                "Min avg turnover (â‚¹ Cr/day)", min_value=0.0, max_value=5000.0,
                value=5.0, step=1.0, key="adv_scanner_min_turnover",
            )
        with c3:
            min_score = st.slider("Minimum scanner score", 0, 100, 0, key="adv_scanner_min_score")
        with c4:
            show_all = st.checkbox("Show all scanned stocks", value=True, key="adv_scanner_show_all")

        risk_c1, risk_c2, risk_c3 = st.columns(3)
        with risk_c1:
            capital = st.number_input("Illustrative capital (â‚¹)", min_value=1000.0, value=100000.0, step=10000.0, key="adv_scanner_capital")
        with risk_c2:
            risk_budget_pct = st.number_input("Risk budget per trade (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.1, key="adv_scanner_risk_budget")
        with risk_c3:
            max_position_pct = st.number_input("Max position value (%)", min_value=1.0, max_value=100.0, value=10.0, step=1.0, key="adv_scanner_position_cap")

    scan_clicked = st.button("ðŸš€ Run Advanced Scan", type="primary", key="adv_scanner_run")
    if scan_clicked:
        if not symbols:
            st.warning("Please provide at least one symbol.")
            return
        # Keep requests bounded and duplicate-free while preserving the user's order.
        symbols = list(dict.fromkeys(symbols))[:500]
        histories: dict[str, pd.DataFrame] = {}
        failed_fetches: list[dict[str, str]] = []
        progress = st.progress(0.0, text="Preparing benchmark dataâ€¦")
        try:
            benchmark_history = get_stock_data("^NSEI", period)
        except Exception as exc:
            benchmark_history = pd.DataFrame()
            st.warning(f"Nifty benchmark download failed: {type(exc).__name__}: {exc}. Relative strength/regime scoring will be neutral or unavailable.")

        for index, symbol in enumerate(symbols, start=1):
            progress.progress(index / len(symbols), text=f"Fetching {symbol} ({index}/{len(symbols)})â€¦")
            try:
                hist = get_stock_data(_to_yahoo_symbol(symbol), period)
                if hist is None or hist.empty:
                    failed_fetches.append({"Symbol": symbol, "Error": "No daily history returned."})
                else:
                    histories[symbol] = hist
            except Exception as exc:
                failed_fetches.append({"Symbol": symbol, "Error": f"{type(exc).__name__}: {exc}"})

        progress.progress(1.0, text="Calculating indicators and rankingâ€¦")
        config = ScannerConfig(min_history_bars=200, min_avg_turnover_cr=float(min_turnover_cr))
        results, summary = scan_universe(histories, benchmark_history, config)
        st.session_state["advanced_scanner_results"] = results
        st.session_state["advanced_scanner_histories"] = {symbol: hist.copy() for symbol, hist in histories.items()}
        st.session_state["advanced_scanner_benchmark_history"] = benchmark_history.copy()
        st.session_state["advanced_scanner_summary"] = summary
        st.session_state["advanced_scanner_failed_fetches"] = failed_fetches
        st.session_state["advanced_scanner_capital"] = float(capital)
        st.session_state["advanced_scanner_risk_budget_pct"] = float(risk_budget_pct)
        st.session_state["advanced_scanner_max_position_pct"] = float(max_position_pct)
        progress.empty()

    results = st.session_state.get("advanced_scanner_results")
    summary = st.session_state.get("advanced_scanner_summary")
    if results is None or summary is None:
        st.caption("Run the scan to generate ranked results. The first scan may take time because daily data is fetched per symbol.")
        return
    if results.empty:
        st.error("No symbols could be analyzed. Check internet access, Yahoo Finance availability and the error table below.")
        failed = st.session_state.get("advanced_scanner_failed_fetches", [])
        if failed:
            st.dataframe(pd.DataFrame(failed), use_container_width=True, hide_index=True)
        return

    regime = summary.get("regime", {})
    breadth = summary.get("breadth", {})
    st.divider()
    st.markdown("#### Market regime & breadth")
    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Nifty regime", regime.get("regime", "Unknown"))
    b2.metric("Stocks scanned", breadth.get("symbols_scanned", 0))
    b3.metric("Advancers / Decliners", f"{breadth.get('advancers', 0)} / {breadth.get('decliners', 0)}")
    b4.metric("Above SMA50", f"{breadth['pct_above_sma50']:.1f}%" if breadth.get("pct_above_sma50") is not None else "â€”")
    b5.metric("Above SMA200", f"{breadth['pct_above_sma200']:.1f}%" if breadth.get("pct_above_sma200") is not None else "â€”")
    if regime.get("benchmark_close") is not None:
        st.caption(
            f"Nifty close: {regime['benchmark_close']:.2f} | "
            f"20D return: {_display_number(regime.get('benchmark_return_20d_pct'))}% | "
            f"60D return: {_display_number(regime.get('benchmark_return_60d_pct'))}% | "
            f"Benchmark bars: {regime.get('history_bars', 'â€”')}"
        )

    displayed = results[results["score"] >= float(min_score)].copy()
    if not show_all:
        displayed = displayed.head(10)

    st.markdown("#### Ranked stocks")
    display_columns = {
        "rank": "Rank", "symbol": "Symbol", "score": "Research Score", "setup": "Setup Classification",
        "close": "Close â‚¹", "change_1d_pct": "1D %", "return20d_pct": "20D %", "return60d_pct": "60D %",
        "relative_strength_60d_pct": "RS vs Nifty 60D (pp)", "rsi14": "RSI14", "macd_hist": "MACD Hist",
        "adx14": "ADX14", "volume_ratio20": "Volume / 20D Avg", "atr_pct": "ATR %",
        "avg_turnover20_cr": "Avg Turnover â‚¹Cr/day", "range_position252d_pct": "52W Range Position %",
        "sma20": "SMA20", "sma50": "SMA50", "sma200": "SMA200", "atr_stop": "Illustrative 2Ã—ATR Stop â‚¹",
        "score_explanation": "Score Explanation",
    }
    if displayed.empty:
        st.warning("No stocks meet the minimum score filter.")
    else:
        table = displayed[[c for c in display_columns if c in displayed.columns]].rename(columns=display_columns)
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.download_button(
            "â¬‡ï¸ Download ranked results (CSV)",
            data=displayed.to_csv(index=False).encode("utf-8"),
            file_name="bharatfinai_advanced_market_scanner.csv",
            mime="text/csv", key="adv_scanner_download",
        )

    st.caption(summary.get("weights_note", ""))
    st.caption("Scores are deterministic indicator summaries. Their weights have not been out-of-sample validated; don't interpret them as probabilities of profit.")

    with st.expander("Inspect component scores & data quality", expanded=False):
        comp_columns = ["symbol", "score", "score_components", "score_weights", "data_flags", "meets_min_history", "meets_min_liquidity"]
        st.dataframe(results[[c for c in comp_columns if c in results.columns]], use_container_width=True, hide_index=True)

    with st.expander("Illustrative position sizing (ATR stop; not an order) ", expanded=False):
        options = results["symbol"].tolist()
        chosen = st.selectbox("Symbol", options, key="adv_scanner_position_symbol")
        row = results.loc[results["symbol"] == chosen].iloc[0]
        entry, stop = row.get("close"), row.get("atr_stop")
        if pd.notna(entry) and pd.notna(stop) and stop < entry:
            try:
                sized = calculate_risk_position_size(
                    capital=float(capital),
                    entry_price=float(entry), stop_price=float(stop),
                    risk_budget_pct=float(risk_budget_pct),
                    max_position_pct=float(max_position_pct),
                )
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Illustrative quantity", f"{sized['quantity']:,}")
                p2.metric("Position value", f"â‚¹{sized['estimated_position_value']:,.2f}")
                p3.metric("Budgeted risk", f"â‚¹{sized['risk_budget']:,.2f}")
                p4.metric("Estimated stop risk", f"â‚¹{sized['estimated_stop_risk']:,.2f}")
                st.caption(f"Stop reference â‚¹{float(stop):,.2f}; calculation excludes fees, slippage, gaps and taxes. It is an educational estimate, not an order recommendation.")
            except ValueError as exc:
                st.warning(str(exc))
        else:
            st.info("A valid ATR stop is not available for this symbol's history.")

    with st.expander("Historical Strategy Validation", expanded=False):
        st.caption(
            "Historical scanner signals ka forward-performance analysis. "
            "Ye simulated trading backtest ya investment recommendation nahi hai."
        )

        saved_histories = st.session_state.get("advanced_scanner_histories", {})

        if not saved_histories:
            st.info("Historical data available nahi hai. Pehle Advanced Scan run karo.")
        else:
            st.caption(f"{len(saved_histories)} stocks ki saved historical data available hai.")

            if st.button("Run Historical Validation", key="adv_scanner_validate"):
                validation_frames = []
                validation_errors = []

                progress_validation = st.progress(0.0, text="Validating historical signals...")

                for index, (symbol, history) in enumerate(saved_histories.items(), start=1):
                    progress_validation.progress(
                        index / len(saved_histories),
                        text=f"Validating {symbol} ({index}/{len(saved_histories)})..."
                    )
                    try:
                        symbol_signals = validate_historical_signals(
                            history,
                            symbol=symbol,
                            horizons=(5, 10, 20),
                        )
                        if not symbol_signals.empty:
                            validation_frames.append(symbol_signals)
                    except Exception as exc:
                        validation_errors.append({
                            "Symbol": symbol,
                            "Error": f"{type(exc).__name__}: {exc}",
                        })

                if validation_frames:
                    validation_results = pd.concat(validation_frames, ignore_index=True)
                else:
                    validation_results = pd.DataFrame()

                st.session_state["advanced_scanner_validation_results"] = validation_results
                st.session_state["advanced_scanner_validation_errors"] = validation_errors
                progress_validation.empty()

            validation_results = st.session_state.get(
                "advanced_scanner_validation_results"
            )

            if validation_results is not None:
                if validation_results.empty:
                    st.warning("Historical period mein koi qualifying scanner signal detect nahi hua.")
                else:
                    st.markdown("##### Forward performance")

                    metric_columns = st.columns(3)

                    for index, horizon in enumerate((5, 10, 20)):
                        stats = summarize_signal_validation(
                            validation_results,
                            horizon=horizon,
                        )

                        with metric_columns[index]:
                            st.metric(
                                f"{horizon}D Win Rate",
                                f"{stats['win_rate_pct']:.1f}%"
                                if stats.get("win_rate_pct") is not None else "N/A",
                            )
                            st.caption(
                                f"Average return: "
                                f"{stats['mean_return_pct']:.2f}%"
                                if stats.get("mean_return_pct") is not None
                                else "Average return: N/A"
                            )
                            st.caption(
                                f"Evaluated: {stats['evaluated_count']} / "
                                f"{stats['signal_count']} signals"
                            )

                    st.markdown("##### 20-day MFE / MAE")

                    actionable = validation_results[
                        validation_results["is_actionable_signal"].fillna(False)
                    ].copy()

                    complete_20d = actionable[
                        actionable["outcome_complete_20d"].fillna(False)
                    ]

                    m1, m2 = st.columns(2)

                    if not complete_20d.empty:
                        m1.metric(
                            "Average MFE",
                            f"{complete_20d['mfe_20d_pct'].mean():.2f}%"
                        )
                        m2.metric(
                            "Average MAE",
                            f"{complete_20d['mae_20d_pct'].mean():.2f}%"
                        )
                    else:
                        m1.metric("Average MFE", "N/A")
                        m2.metric("Average MAE", "N/A")

                    st.markdown("##### Setup-wise performance")

                    if not actionable.empty:
                        setup_table = (
                            actionable.groupby("setup")
                            .agg(
                                Signals=("symbol", "count"),
                                Average_20D_Return=("forward_return_20d_pct", "mean"),
                                Median_20D_Return=("forward_return_20d_pct", "median"),
                                Win_Rate=("forward_return_20d_pct",
                                          lambda values: (values.dropna() > 0).mean() * 100
                                          if values.notna().any() else float("nan")),
                            )
                            .reset_index()
                        )

                        st.dataframe(
                            setup_table,
                            use_container_width=True,
                            hide_index=True,
                        )

                    st.markdown("##### Historical signal records")

                    st.dataframe(
                        validation_results,
                        use_container_width=True,
                        hide_index=True,
                    )

                    st.download_button(
                        "Download Historical Validation CSV",
                        data=validation_results.to_csv(index=False).encode("utf-8"),
                        file_name="bharatfinai_historical_validation.csv",
                        mime="text/csv",
                        key="adv_scanner_validation_download",
                    )

                validation_errors = st.session_state.get(
                    "advanced_scanner_validation_errors", []
                )
                if validation_errors:
                    with st.expander(
                        f"Validation errors ({len(validation_errors)})",
                        expanded=False,
                    ):
                        st.dataframe(
                            pd.DataFrame(validation_errors),
                            use_container_width=True,
                            hide_index=True,
                        )
    failed_fetches = st.session_state.get("advanced_scanner_failed_fetches", [])
    analysis_errors = breadth.get("symbols_failed", [])
    if failed_fetches or analysis_errors:
        with st.expander(f"Data issues ({len(failed_fetches) + len(analysis_errors)})", expanded=False):
            if failed_fetches:
                st.markdown("**Fetch failures**")
                st.dataframe(pd.DataFrame(failed_fetches), use_container_width=True, hide_index=True)
            if analysis_errors:
                st.markdown("**Analysis failures**")
                st.dataframe(pd.DataFrame(analysis_errors), use_container_width=True, hide_index=True)




