# Q3 Inverse — Backtest Study Results

**Run Date:** 2026-04-04
**Instrument:** NQ (Nasdaq Futures)
**Data Source:** Databento (GLBX.MDP3, ohlcv-1m, continuous contract)
**Data Cost:** $0.0031

---

## Summary Statistics

| Metric | Value |
|--------|-------|
| Date Range | 2014-09-05 – 2025-08-29 |
| Trading Days | 2,837 |
| Total Raw Setups | 8,409 |
| WIN/LOSS Trades | 2,289 |
| Expired | 6 |
| **Win Rate** | **52.9%** |
| **EV/Trade** | **+0.205R** |
| **Profit Factor** | **1.43** |
| **Sharpe Ratio** | **3.10** |
| **Combined Edge (CE)** | **0.293** |
| **Total P&L** | **$105,346** |
| Max Drawdown | 18.2% |
| Min Equity | $4,275 |
| Max Consecutive Wins | 11 |
| Max Consecutive Losses | 9 |
| Account Size | $4,500 |
| Risk/Trade | $225 |

---

## Model Parameters

| Parameter | Value |
|-----------|-------|
| Stop Loss | 8 BPS (0.08%) |
| TP1 | 10 BPS (0.10%) |
| R:R Ratio | 1.25:1 |
| Exit Split | 90% at TP1, 10% runner |
| Runner Management | BE stop after TP1, hold to EOD |
| Breakeven Win Rate | 44.4% |

---

## Active Q3 Windows

| Cycle | Window (ET) | Session |
|-------|-------------|---------|
| 10 | 08:15 – 08:38 | NY (pre-open) |
| 11 | 09:45 – 10:08 | NY |
| 12 | 11:15 – 11:38 | NY |

---

## Performance by Q3 Cycle

| Cycle | Direction | Win Rate | EV | PF | Trades |
|-------|-----------|----------|-----|-----|--------|
| 09:45–10:08 | LONG | **56.6%** | **+0.269R** | **1.62** | 454 |
| 09:45–10:08 | SHORT | **55.3%** | **+0.254R** | **1.57** | 485 |
| 11:15–11:38 | LONG | 52.8% | +0.220R | 1.47 | 163 |
| 08:15–08:38 | SHORT | 52.1% | +0.188R | 1.39 | 505 |
| 11:15–11:38 | SHORT | 49.5% | +0.103R | 1.20 | 212 |
| 08:15–08:38 | LONG | 49.1% | +0.149R | 1.29 | 470 |

**Best window: Cycle 11 (09:45–10:08)** — both directions above 55% WR, +0.25R EV.

---

## Performance by Kick-Off Type

| Kick-Off | Win Rate | EV | PF | Trades |
|----------|----------|-----|-----|--------|
| Liquidity Sweep | 52.9% | +0.206R | 1.44 | 2,287 |
| PD Array Rejection | 0.0% | -1.000R | 0.00 | 2 |

Virtually all setups trigger via liquidity sweep. PD array rejection is negligible (2 trades).

---

## Performance by Direction

| Direction | Win Rate | EV | PF | Trades |
|-----------|----------|-----|-----|--------|
| LONG | 52.8% | +0.210R | 1.45 | 1,087 |
| SHORT | 52.9% | +0.200R | 1.42 | 1,202 |

Balanced — no directional bias.

---

## Performance by Day of Week

| Day | Direction | Win Rate | EV | PF | Trades |
|-----|-----------|----------|-----|-----|--------|
| **Tue** | **SHORT** | **56.3%** | **+0.303R** | **1.69** | 238 |
| **Tue** | **LONG** | **54.7%** | **+0.243R** | **1.54** | 201 |
| **Thu** | **SHORT** | **54.2%** | **+0.247R** | **1.54** | 264 |
| Mon | LONG | 53.4% | +0.222R | 1.48 | 208 |
| Wed | SHORT | 53.3% | +0.214R | 1.46 | 240 |
| Wed | LONG | 52.2% | +0.206R | 1.43 | 201 |
| Fri | SHORT | 52.1% | +0.152R | 1.32 | 236 |
| Fri | LONG | 52.0% | +0.214R | 1.45 | 244 |
| Thu | LONG | 51.9% | +0.170R | 1.35 | 233 |
| Mon | SHORT | 48.2% | +0.069R | 1.13 | 224 |

**Best day: Tuesday** — both directions above 54% WR. **Worst: Monday SHORT** (48.2%).

---

## Top 15 Combos (by EV)

| Combo | Win Rate | EV | PF | Trades |
|-------|----------|-----|-----|--------|
| **Tue 09:00 SHORT** | **72.9%** | **+0.717R** | **3.65** | 59 |
| **Fri 09:00 LONG** | **72.9%** | **+0.640R** | **3.37** | 48 |
| **Wed 09:00 LONG** | **71.8%** | **+0.584R** | **3.07** | 39 |
| Tue 11:00 LONG | 65.4% | +0.495R | 2.43 | 26 |
| Fri 09:00 SHORT | 65.4% | +0.487R | 2.41 | 52 |
| Wed 09:00 SHORT | 65.6% | +0.476R | 2.38 | 61 |
| Thu 09:00 LONG | 63.2% | +0.412R | 2.12 | 57 |
| Mon 09:00 LONG | 62.3% | +0.393R | 2.04 | 53 |
| Thu 08:00 SHORT | 56.2% | +0.335R | 1.76 | 105 |
| Fri 11:00 LONG | 53.1% | +0.327R | 1.70 | 32 |
| Tue 09:00 LONG | 57.1% | +0.309R | 1.72 | 42 |
| Mon 09:00 SHORT | 55.4% | +0.279R | 1.62 | 56 |
| Thu 10:00 SHORT | 58.1% | +0.275R | 1.66 | 62 |
| Tue 11:00 SHORT | 57.1% | +0.252R | 1.59 | 49 |
| Tue 12:00 LONG | 57.1% | +0.249R | 1.58 | 7 |

**Key finding:** The 09:00 hour (Cycle 11: 09:45–10:08) dominates the top combos with 63–73% WR across all days.

---

## Year-over-Year Performance

| Year | Win Rate | EV | PF | Trades |
|------|----------|-----|-----|--------|
| 2014 | 60.5% | +0.420R | 2.06 | 38 |
| 2015 | 59.2% | +0.377R | 1.93 | 152 |
| 2016 | 51.6% | +0.118R | 1.24 | 126 |
| 2017 | 48.2% | +0.132R | 1.26 | 114 |
| 2018 | 53.5% | +0.180R | 1.39 | 211 |
| 2019 | 53.5% | +0.227R | 1.49 | 187 |
| 2020 | 46.8% | +0.038R | 1.07 | 237 |
| 2021 | 52.3% | +0.206R | 1.43 | 243 |
| 2022 | 54.4% | +0.260R | 1.57 | 252 |
| 2023 | **56.1%** | **+0.300R** | **1.68** | 269 |
| 2024 | 54.1% | +0.219R | 1.48 | 283 |
| 2025 | 48.0% | +0.098R | 1.19 | 177 |

Positive EV every single year. Worst year: 2020 (COVID volatility). Best recent: 2023.

---

## MAE / MFE Study

| Metric | MAE (Adverse) | MFE (Favorable) |
|--------|---------------|-----------------|
| Median | 0.4659% | 0.5063% |
| p90 | 1.5898% | 1.6384% |
| Mean | 0.7049% | 0.7320% |
| **Optimal SL** | **0.0438%** | — |
| **PTQ Level** | — | **0.0547%** |
| PTQ Reach Rate | — | 95.0% |

---

## Structural Stats (TP1 + Runner)

| Metric | Value |
|--------|-------|
| TP1 Hit Rate | 52.9% |
| Runner Ran Further | 14.3% of winners |
| Runner Median R | 8.326R |
| Runner Mean R | 10.749R |

When the runner runs, it runs **big** — median 8.3R, mean 10.7R.

---

## Detection Chain & Filter Impact

| Filter | Setups Rejected |
|--------|----------------|
| Time Distortion (choppy leg) | — |
| No Kick-Off Condition | — |
| No Inverse FVG | — |
| IFVG in Wrong Zone | — |
| No 50% Retracement | — |
| Active Trade Blocking | — |
| **Valid Setups** | **2,295** |
| **Resolved (WIN/LOSS)** | **2,289** |

---

## Entry Rules

1. Bar must be in active Q3 window (or late Q2 = last 5 min before Q3)
2. Clear directional leg on 1m (min 10 pts / 5 bars)
3. Kick-off condition met (liquidity sweep, time level rejection, or PD array rejection)
4. FVG detected on 1m (same trading day, resets 18:00 EST)
5. FVG inversed (close through by >= 8 ticks / 2.0 pts)
6. IFVG in correct zone (shorts in premium, longs in discount of leg)
7. Price retraces to 50% of IFVG zone
8. No active trade already open

---

## Key Levels Referenced

- **TMSO:** Q2 opening price of current 90-min cycle
- **Midnight Open:** 00:00 ET
- **NY Open:** 07:30 ET
- **PM Open:** 13:30 ET
- **5m/15m FVGs:** For PD array kick-off condition

---

## Data Infrastructure

- **Database:** `candle_science.duckdb` (249 MB)
- **Table:** `nq_1m` — 3,757,126 total 1-minute bars
- **RTH Bars:** 1,494,607 (07:00–16:00 ET)
- **Resampled:** 301,755 (5m) + 102,402 (15m) bars
- **Engine:** `q3_inverse_backtest.py` (~1,900 lines Python)
- **Dashboard:** `q3_inverse_dashboard.html` (7-tab interactive)

---

## How to Reproduce

```bash
# Install dependencies
pip install duckdb pandas numpy scipy databento

# Set API key (only needed for data fetch)
export DATABENTO_API_KEY="<your_key>"

# Fetch data (if DB doesn't exist)
python3 "../archive/Fractal Sweep/fetch_data.py" --symbol NQ

# Copy DB to expected location
cp "../archive/Fractal Sweep/candle_science.duckdb" "../Fractal Sweep/"

# Run backtest
python3 q3_inverse_backtest.py

# Serve dashboard
cd ..
python3 -m http.server 8001
# Open: http://localhost:8001/Q3%20Inverse/q3_inverse_dashboard.html
```
