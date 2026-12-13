# BharatFinAI — Advanced Market Scanner Phase 1

This starter package adds an **additional** research-scanner section above the existing legacy scanner. It does not delete or rewrite the existing legacy scanner block.

## Included

- `core/market_scanner_engine.py`: OHLCV indicators, market-regime label, breadth, relative strength versus Nifty, transparent weighted scoring, six setup classifications, ATR stop reference and capped illustrative risk sizing.
- `ui/market_scanner_tab.py`: Streamlit interface, Nifty 50 snapshot/custom universe selection, data-fetch progress/errors, ranked table and CSV export.
- `data/nifty50_universe.csv`: dated universe snapshot for reference.
- `tests/test_market_scanner_engine.py`: deterministic unit tests using synthetic OHLCV data (no live network needed).
- `apply_market_scanner_phase1.py`: guarded installer that makes a backup before changing `app_main.py` and adds a minimal import/call hook.

## Install into the local project

1. Copy this ZIP into `C:\Users\Dhananjay\Documents\BharatFinAI`.
2. Extract the ZIP **into that project folder**, keeping its `core`, `ui`, `data`, and `tests` folders. When Windows asks to merge folders, allow it; this package adds new files and does not intentionally overwrite existing files.
3. Open VS Code Terminal and run:

```powershell
cd "C:\Users\Dhananjay\Documents\BharatFinAI"
.\venv\Scripts\python.exe -m py_compile core\market_scanner_engine.py ui\market_scanner_tab.py tests\test_market_scanner_engine.py
.\venv\Scripts\python.exe -m unittest discover -s tests -p "test_market_scanner_engine.py" -v
```

4. If both checks pass, integrate the UI by running:

```powershell
.\venv\Scripts\python.exe .\apply_market_scanner_phase1.py
```

The installer writes a timestamped `app_main_backup_before_market_scanner_phase1_*.py` backup before editing `app_main.py`. It fails without writing if expected anchors are missing. Check the printed backup name.

5. Compile the application and run the focused test again:

```powershell
.\venv\Scripts\python.exe -m py_compile app_main.py core\market_scanner_engine.py ui\market_scanner_tab.py
.\venv\Scripts\python.exe -m unittest discover -s tests -p "test_market_scanner_engine.py" -v
```

6. Start BharatFinAI as usual (for example, `streamlit run app_main.py`) and open the **Market Scanner** tab. The Advanced Research Scanner appears above the existing scanner.

## Phase 1 behavior and limits

- Default universe is a dated 50-symbol snapshot. Keep it in sync with the official NSE Indices constituent file after changes. The app explicitly displays the snapshot date.
- Data comes from the existing `get_stock_data` wrapper (Yahoo Finance/yfinance in this project). Data can be incomplete, delayed or unavailable; failed symbols are shown.
- 52-week high/low/position only appear when at least 252 daily bars exist. A 3-month/6-month partial-window range is not mislabeled as 52-week position.
- ATR stop is an illustrative `Close − 2 × ATR(14)` reference. The quantity calculator uses a risk-budget and position-value cap, and excludes slippage, fees, taxes, gap risk and execution constraints.
- Initial score weights are transparent engineering defaults: trend 20%, relative strength 20%, momentum 15%, volume 10%, liquidity 10%, volatility risk 10%, regime fit 5%, data quality 10%. They are **not** statistically validated/optimized.
- This phase does not include historical backtesting, out-of-sample validation, sector-relative strength, fundamentals, automated Nifty 100/500 constituent refresh, or AI-generated narrative. Those are later phases.

## Nifty 50 universe source

Official index page: https://www.nseindia.com/static/products-services/indices-nifty50-index

The included symbol snapshot was checked against a constituent list that stated it was checked against the official NSE Indices constituent file on 2026-10-06: https://marketxls.com/nifty-50-stock-list-download

Please verify the latest official file before relying on the universe, as index members can change at rebalances.
