# Q3 Inverse — Probability Engine

PhD-level statistical study of the JD Q3 Inverse trading model on NQ futures (11+ years of 1-minute data).

## Quick Start

```bash
# 1. Install dependencies
pip install duckdb pandas numpy scipy

# 2. Run the backtest engine
python3 q3_inverse_backtest.py

# 3. Serve the dashboard
cd ..  # repo root
python3 -m http.server 8001

# 4. Open in browser
# http://localhost:8001/Q3%20Inverse/q3_inverse_dashboard.html
# Click "Load q3_inverse_results.json" and select the generated file
```

## What It Does

Scans 11+ years of NQ 1-minute data for Inverse Fair Value Gap setups that occur within specific 90-minute market cycle Q3 windows (08:15, 09:45, 11:15 ET).

### Entry Logic
1. Identify directional leg with premium/discount zones
2. Detect kick-off condition (liquidity sweep, time level rejection, or PD array rejection)
3. Find FVG that gets inversed during Q3
4. Enter at 50% retracement of the inverse FVG

### Risk Management
- Stop: 8 BPS (0.08%) from entry
- TP1: 10 BPS (0.10%) — 90% position exits
- Runner: 10% with break-even stop, holds to end of day

## Dashboard Tabs

| Tab | Content |
|-----|---------|
| Overview | Win rate, EV, profit factor, equity, direction summary |
| Edge | Breakdowns by hour, session, day of week, year, cycle, kick-off type |
| Risk | Equity curve, drawdown, R-distribution, filter impact |
| MAE Study | Maximum Adverse Excursion analysis with optimal stop recommendations |
| MFE Study | Maximum Favorable Excursion with PTQ and target optimization |
| Trades | Full trade log with filters and CSV export |
| Profiles | Risk profile comparison |

## Files

| File | Purpose |
|------|---------|
| `q3_inverse_backtest.py` | Backtest engine (~1900 lines) |
| `q3_inverse_dashboard.html` | Interactive dashboard |
| `q3_inverse_results.json` | Pre-computed results (generated) |
| `CLAUDE.md` | Technical documentation |

## Requirements

- Python 3.9+
- DuckDB database at `../Fractal Sweep/candle_science.duckdb` with `nq_1m` table
- Dependencies: `duckdb`, `pandas`, `numpy`, `scipy`
