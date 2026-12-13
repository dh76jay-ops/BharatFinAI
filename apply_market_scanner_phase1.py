"""Safely connect the new Market Scanner Phase-1 UI to app_main.py."""
from datetime import datetime
from pathlib import Path
import shutil
import sys

root = Path.cwd()
main_file = root / "app_main.py"
engine_file = root / "core" / "market_scanner_engine.py"
ui_file = root / "ui" / "market_scanner_tab.py"

if not main_file.exists():
    raise SystemExit("ERROR: app_main.py not found. Run this script from the BharatFinAI project root.")
if not engine_file.exists() or not ui_file.exists():
    raise SystemExit("ERROR: Missing core/market_scanner_engine.py or ui/market_scanner_tab.py. Extract the ZIP into the project root first.")

text = main_file.read_text(encoding="utf-8")
import_line = "from ui.market_scanner_tab import render_advanced_market_scanner"
call_line = "    render_advanced_market_scanner(get_stock_data)"

if import_line not in text:
    anchor = "from ui.risk_tab import render_risk_tab"
    if anchor not in text:
        raise SystemExit("ERROR: Couldn't find the expected import anchor in app_main.py. No changes were made.")
    text = text.replace(anchor, anchor + "\n" + import_line, 1)

if call_line not in text:
    tab_anchor = "with tab2:\n"
    if text.count(tab_anchor) != 1:
        raise SystemExit("ERROR: Expected exactly one 'with tab2:' block. No changes were written; manual integration is needed.")
    text = text.replace(
        tab_anchor,
        tab_anchor + call_line + "\n    st.divider()\n",
        1,
    )

backup = root / f"app_main_backup_before_market_scanner_phase1_{datetime.now():%Y%m%d_%H%M%S}.py"
shutil.copy2(main_file, backup)
main_file.write_text(text, encoding="utf-8")
print("Advanced Market Scanner Phase 1 integrated successfully.")
print(f"Backup: {backup.name}")
print("Next: run py_compile and the focused scanner tests from the README.")
