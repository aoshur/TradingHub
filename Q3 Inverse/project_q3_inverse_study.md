---
name: Q3 Inverse Study Project Plan
description: New Q3 Inverse backtesting project modeled after Fractal Sweep dashboard — research gathered, not yet implemented
type: project
---

## Goal

Create a new Q3 Inverse backtesting project with the same layout, tabs, and PhD-level statistical study as the Fractal Sweep project, using NQ data.

## Fractal Sweep Project Structure (Template)

**Location:** `C:\Users\aoshu\Documents\TradingHub-main\TradingHub-main\Fractal Sweep\`

**Core Files:**
- `model_stats.py` (99KB) — sweep+CISD detection engine, outputs `model_stats.json`
- `model_stats.json` (9.7MB) — pre-computed backtest results across all 4 models
- `model_dashboard.html` (274KB) — interactive probability dashboard
- `daily_update.py` (8.3KB) — fetches new bars from Databento
- `master_backtester.py` (36KB) — additional backtesting
- `sltp_analyzer.py` (35KB) — SL/TP analysis
- `CLAUDE.md` / `README.md` — documentation

**Stack:** Python 3.14 + DuckDB 1.4.4 + pandas + numpy + scipy. No web framework — dashboards are standalone HTML.

**Database:** `candle_science.duckdb` — tables `nq_1m`, `es_1m` (11+ years of 1-min data). Timestamps stored as `TIMESTAMPTZ (America/Toronto)`, converted to ET for analysis.

**Dashboard Tabs (8 page-level tabs):**
1. **Overview** — meta cards (total trades, win rate, EV, PF, avg risk, avg RR, avg MAE/MFE), head-to-head long vs short comparison, summary stats
2. **Edge** — edge breakdowns (by hour, by session, by day of week, by year, direction summary)
3. **Risk** — equity curve, drawdown analysis, risk metrics
4. **MAE Study** — Maximum Adverse Excursion analysis (distribution, optimal stop placement, hourly normalization)
5. **MFE Study** — Maximum Favorable Excursion analysis (distribution, PTQ levels, target optimization)
6. **Trades** — individual trade list with filters
7. **Profiles** — risk profile comparison (12 profiles: 10 fixed-%, 2 structural/split-exit)
8. **Live Scanner** — real-time TradingView indicator status

**Model Tabs (top bar):** 4 timeframe pair models (4H_15M, 1H_5M, 1H_3M, 30M_3M)

**Mode Strip:** Sweep mode (PREV) + CISD mode + Risk profile selector pills

**Key Metrics Computed:**
- Win rate, EV, profit factor, avg risk pts, avg RR
- MAE/MFE as % of entry price AND as % of hourly range (regime-normalized)
- PTQ (Protect the Queen) — MFE breakeven trigger
- Optimal SL from MAE distribution
- Equity tracking: min equity, max DD ($), max DD (%)
- Walk-forward regime analysis (train/test overfitting score)
- Breakdowns: by hour, session, DOW, year, direction

**Fractal Sweep Model Logic:**
1. Prior candle high/low swept during Q1 of next candle
2. Price returns inside prior range within Q1
3. CISD confirms on lower timeframe (body-only, no bar limit)
4. Entry: next candle open | Stop: sweep extreme | Target: 1R structural

## Q3 Inverse Model (From TradingView Indicator)

**Script:** "Q3 Inverse 60/90m Cycles" — Pine Script v6 indicator on CME_MINI:NQM2022 at 2-min TF.

**Known Features (from memory + chart state):**
- 3H/1H/9:30 boxes
- HOD/LOD tracking
- BP (Balance Point) targets
- 90M Q1-Q4 cycles
- BISI/SIBI FVGs (1M-4H)
- Currently loaded on chart as entity `VFKX1m`
- Two saved versions: "Daily Classification" (v2.0) and "Q3 Inverse 60/90" (v188.0)

**Still Needed:**
- Full Pine Script source code reading to extract exact model logic
- Define what constitutes a Q3 Inverse setup for backtesting
- Define entry, stop, target rules
- Define model variants (timeframe combinations)
- Define filters and thresholds

## Status

Research phase — gathered Fractal Sweep template structure. Need to read Q3 Inverse Pine source to define the backtesting model before implementation. User interrupted initial source reading — to be continued.

**Why:** User wants a PhD-level statistical study of the Q3 Inverse model matching the rigor and presentation of the Fractal Sweep dashboard.

**How to apply:** Use Fractal Sweep as the exact template for folder structure, file layout, dashboard tabs, and statistical methodology. Adapt the detection engine to Q3 Inverse cycle logic instead of sweep+CISD logic.
