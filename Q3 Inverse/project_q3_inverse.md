---
name: Q3 Inverse Backtesting Project
description: Context for Q3 Inverse 60/90m Cycles Pine Script indicator and backtesting issue
type: project
---

The user is working on a TradingView Pine Script indicator called **"Q3 Inverse 60/90m Cycles"** (saved script ID: VFKX1m).

**What it is:** A Pine Script v6 `indicator()` (not a `strategy()`) on CME_MINI:NQM2022 at 2-minute timeframe. Features: 3H/1H/9:30 boxes, HOD/LOD, BP targets, 90M Q1-Q4 cycles, BISI/SIBI FVGs (1M-4H).

**The backtesting issue:** The Strategy Tester shows "No strategy found on chart" because the script uses `indicator()` not `strategy()`. The user wants backtesting to work — this likely means adding a `strategy()` declaration or a backtest section within the indicator.

**Known warnings (non-blocking):**
- Line 9: `shorttitle` is 13 chars, must be ≤10
- Lines 1090, 1233, 1324: shadowing variable `_ml` in parent scope

**Why:** The user experienced a "picture size limit 2000px" error in Claude Code session due to large screenshots, requiring a fresh session. Context was lost.

**How to apply:** When user asks about Q3 Inverse or backtesting, read the script from TradingView using `pine_get_source` and look for backtest-related logic. The script is an indicator — backtesting likely needs to be implemented or fixed within it.
