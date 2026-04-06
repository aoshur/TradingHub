# Q3 Inverse

Statistical backtesting engine for NQ futures. Detects Inverse Fair Value Gap entries filtered through 90-minute Q3 time windows across 11+ years of 1-minute data.

## Stack
- Python 3.9+ + DuckDB + pandas + numpy + scipy
- No web framework — dashboard is standalone HTML

## Database
- `../Fractal Sweep/candle_science.duckdb` — shared DB, table: `nq_1m`
- Schema: `timestamp TIMESTAMPTZ, open, high, low, close DOUBLE, volume BIGINT`
- Timestamps stored as `TIMESTAMP WITH TIME ZONE (America/Toronto)`
- Always convert to ET: `timezone('America/New_York', timestamp)`

## Key Files
- `q3_inverse_backtest.py` — detection engine -> `q3_inverse_results.json`
- `q3_inverse_dashboard.html` — interactive probability dashboard (loads JSON)

## Running
```bash
python3 q3_inverse_backtest.py              # run backtest
python3 q3_inverse_backtest.py --table es_1m  # ES instead of NQ
python3 -m http.server 8001                  # serve dashboard
```

## Trading Model — Q3 Inverse

### Concept
Identifies high-probability Inverse FVG entries by requiring them to occur inside specific 90-minute market cycle Q3 windows.

### Active Q3 Windows (NY Session only)
| Cycle | Window | Session |
|-------|--------|---------|
| 10 | 08:15–08:38 ET | NY (pre-open) |
| 11 | 09:45–10:08 ET | NY |
| 12 | 11:15–11:38 ET | NY |

90-minute cycle anchor = 18:00 EST. Q3 = cycle_start + 45:00.

### Detection Steps
1. **Time filter:** Current bar in active Q3 window (or late Q2 = last 5 min before Q3)
2. **Directional leg:** Min 10 pts / 5 bars swing on 1m. Skip if Time Distortion (choppy)
3. **Kick-off condition** (at least one in late Q2 / Q3):
   - (a) Liquidity sweep: 3-bar pivot taken out
   - (b) Time level rejection: wick through MO/NYO/PMO/TMSO, close back
   - (c) PD array rejection: wick through 5m/15m FVG, close back
4. **FVG detection:** 3-candle gap on 1m (same trading day, resets at 18:00 EST)
5. **Inversion:** Close through FVG by >= 8 ticks (2.0 pts)
6. **Premium/discount filter:** Shorts in premium (above leg midpoint), longs in discount
7. **Entry:** 50% retracement of IFVG zone. No retracement = no entry
8. **Active trade rule:** Don't exit current trade for new Q3 setup

### Risk Profile: `q3_8bps`
- Stop: 8 BPS (0.08%) from entry
- TP1: 10 BPS (0.10%) in favorable direction (R:R = 1.25:1)
- 90% exits at TP1
- 10% runner with BE stop after TP1 → holds to EOD (16:00 ET)
- `net_r = 0.90 * 1.25 + 0.10 * runner_exit_r`

### Key Levels
- **TMSO:** Q2 opening price (cycle_start + 22m30s)
- **Midnight Open:** 00:00 ET open
- **NY Open:** 07:30 ET open
- **PM Open:** 13:30 ET open

## Key Constants
| Constant | Value | Meaning |
|----------|-------|---------|
| `STOP_BPS` | 8 | 0.08% stop distance |
| `TP1_BPS` | 10 | 0.10% target distance |
| `INVERSION_PTS` | 2.0 | 8 ticks = 2.0 pts for NQ |
| `MIN_LEG_POINTS` | 10.0 | Minimum leg size |
| `MIN_LEG_BARS` | 5 | Minimum bars in leg |
| `LATE_Q2_MINUTES` | 5 | Late Q2 window |
| `ACCOUNT_SIZE` | $4,500 | Starting equity |
| `RISK_PER_TRADE` | $225 | Fixed risk |
| `POINT_VALUE` | $2.00 | MNQ point value |

## JSON Output Schema
```json
{
  "Q3_INVERSE": {
    "profiles": {
      "q3_8bps": {
        "meta": {...},
        "by_hour": [...],
        "by_session": [...],
        "by_dow": [...],
        "by_cycle": [...],
        "by_kickoff": [...],
        "heatmap": [...],
        "top_combos": [...],
        "by_year": [...],
        "r_hist": [...],
        "dir_summary": [...],
        "risk_stats": {...},
        "rich_mae": {...},
        "rich_mfe": {...},
        "recent_trades": [...],
        "filter_impact": [...],
        "by_tf": {...}
      }
    }
  }
}
```

## Aggregation
`agg(g)` returns: `n, wins, wr, ev, pf, avg_risk_pts, avg_rr, avg_mae, avg_mfe, avg_mae_hr, avg_mfe_hr`

## Filter Impact
Cumulative rejection analysis: Time Distortion -> No Kickoff -> No IFVG -> Wrong Zone -> No Retracement -> Active Trade
