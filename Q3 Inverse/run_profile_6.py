#!/usr/bin/env python3
"""
Profile 6: "Pyramid 5/18 BPS LON/NY"
  - Cycles 7-15
  - SL: 5 BPS (0.05%) from entry
  - Initial: 50% size at 50% IFVG retracement
  - Add 25% at PTQ (0.23%) → BE stop on all
  - Add 25% at 10 BPS (0.10%) → full size, BE stop
  - TP1: 18 BPS (0.18%) → 90% exits
  - Runner: 10% to EOD with BE stop
  - $225 max risk cap
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

from q3_inverse_backtest import (
    connect, load_1m, resample, df_to_arrays, df_1m_to_arrays,
    precompute_time_levels, precompute_hourly_ranges,
    detect_q3_setups, build_model_stats,
    ALL_CYCLE_DEFS, CYCLE_LABELS,
    DB_PATH, OUT_PATH, TABLE,
    MIN_RISK_PTS, MAX_RISK_PTS, OUTCOME_MAX_BARS,
    ACCOUNT_SIZE, RISK_PER_TRADE, POINT_VALUE,
)

CYCLE_DEFS_7_15 = ALL_CYCLE_DEFS
PROFILE_KEY = 'pyramid_5_18_lon_ny'

# Profile constants
SL_BPS = 5       # 0.05%
TP_BPS = 18      # 0.18%
PTQ_BPS = 2.3    # 0.023% (PTQ = 0.2263%)
ADD2_BPS = 10    # 0.10% (halfway to TP)
TP1_EXIT_PCT = 0.90
RUNNER_PCT = 0.10
MAX_RISK_PTS_CAP = RISK_PER_TRADE / POINT_VALUE  # 112.5 pts


def resolve_pyramid(m1_arrs, pending):
    """
    Pyramid resolver:
      - Enter 50% size
      - Add 25% at PTQ (0.23%), move all to BE
      - Add 25% at 10 BPS, BE on all
      - TP1 at 18 BPS: 90% of current size exits
      - Runner 10% to EOD with BE
      - If stop hit before PTQ: lose 0.5R (50% size × 1R)
      - If BE hit after PTQ: 0R (protected)

    Returns list of (outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r)
    """
    ts_ns  = m1_arrs['ts_ns']
    highs  = m1_arrs['high']
    lows   = m1_arrs['low']
    closes = m1_arrs['close']
    N      = len(ts_ns)

    results = []
    for e in pending:
        entry_price  = e['entry_price']
        stop_price   = e['stop_price']
        direction    = e['direction']
        eod_idx      = e['eod_idx']

        risk = abs(entry_price - stop_price)
        if risk < 0.25 or risk > MAX_RISK_PTS_CAP:
            results.append(('INVALID', 0.0, 0.0, 0.0, False, 0.0))
            continue

        # Compute price levels
        sl_dist  = entry_price * SL_BPS / 10000.0
        ptq_dist = entry_price * PTQ_BPS / 1000.0   # PTQ_BPS is 2.3 → 0.23%
        add2_dist = entry_price * ADD2_BPS / 10000.0
        tp_dist  = entry_price * TP_BPS / 10000.0

        if direction == 'LONG':
            sl_price  = entry_price - sl_dist
            ptq_price = entry_price + ptq_dist
            add2_price = entry_price + add2_dist
            tp_price  = entry_price + tp_dist
        else:
            sl_price  = entry_price + sl_dist
            ptq_price = entry_price - ptq_dist
            add2_price = entry_price - add2_dist
            tp_price  = entry_price - tp_dist

        start = int(np.searchsorted(ts_ns, e['entry_ts_ns'], side='right'))
        end   = min(start + OUTCOME_MAX_BARS, N)
        if eod_idx is not None and eod_idx < end:
            end = eod_idx + 1
        if start >= N or start >= end:
            results.append(('EXPIRED', 0.0, 0.0, 0.0, False, 0.0))
            continue

        h = highs[start:end]
        l = lows[start:end]

        # MAE / MFE over full window
        if direction == 'LONG':
            mae_pct = round(float(max(0.0, entry_price - l.min()) / entry_price * 100), 4)
            mfe_pct = round(float(max(0.0, h.max() - entry_price) / entry_price * 100), 4)
        else:
            mae_pct = round(float(max(0.0, h.max() - entry_price) / entry_price * 100), 4)
            mfe_pct = round(float(max(0.0, entry_price - l.min()) / entry_price * 100), 4)

        # Bar-by-bar simulation
        size = 0.50          # start with 50% size
        be_active = False
        ptq_added = False
        add2_added = False
        tp_hit = False
        net_r = 0.0
        runner_exit_r = 0.0

        for bi in range(len(h)):
            bar_h = h[bi]
            bar_l = l[bi]

            # Check stop / BE
            if be_active:
                be_hit = (direction == 'LONG' and bar_l <= entry_price) or \
                         (direction == 'SHORT' and bar_h >= entry_price)
                if be_hit:
                    # All remaining exits at BE = 0 R contribution
                    net_r += 0.0
                    size = 0.0
                    break
            else:
                sl_hit = (direction == 'LONG' and bar_l <= sl_price) or \
                         (direction == 'SHORT' and bar_h >= sl_price)
                if sl_hit:
                    # Stop hit on current size
                    net_r = -size  # e.g., -0.5R if still at 50%
                    size = 0.0
                    break

            # Check PTQ add (first add)
            if not ptq_added:
                ptq_hit = (direction == 'LONG' and bar_h >= ptq_price) or \
                          (direction == 'SHORT' and bar_l <= ptq_price)
                if ptq_hit:
                    size += 0.25  # now 75%
                    ptq_added = True
                    be_active = True  # move all to BE

            # Check add2 (second add)
            if ptq_added and not add2_added:
                add2_hit = (direction == 'LONG' and bar_h >= add2_price) or \
                           (direction == 'SHORT' and bar_l <= add2_price)
                if add2_hit:
                    size += 0.25  # now 100%
                    add2_added = True

            # Check TP
            tp_reached = (direction == 'LONG' and bar_h >= tp_price) or \
                         (direction == 'SHORT' and bar_l <= tp_price)
            if tp_reached:
                tp_hit = True
                tp_r = tp_dist / sl_dist  # R multiple of TP (18/5 = 3.6R)
                # 90% of current size exits at TP
                exit_size = size * TP1_EXIT_PCT
                net_r += exit_size * tp_r
                size = size * RUNNER_PCT  # runner remains
                break

        # Handle remaining size (runner or EOD)
        if size > 0.001:
            # Mark to market at last bar
            last_close = closes[min(start + len(h) - 1, N - 1)]
            if direction == 'LONG':
                exit_r = (last_close - entry_price) / sl_dist
            else:
                exit_r = (entry_price - last_close) / sl_dist

            if be_active:
                exit_r = max(0.0, exit_r)

            runner_exit_r = round(float(exit_r), 3)
            net_r += size * exit_r

        net_r = round(float(net_r), 3)

        if tp_hit:
            outcome = 'WIN'
        elif net_r <= -0.45:
            outcome = 'LOSS'
        else:
            outcome = 'EXPIRED'

        results.append((outcome, net_r, mae_pct, mfe_pct, tp_hit, runner_exit_r))

    return results


def main():
    print("=" * 60)
    print("  Profile 6: Pyramid 5/18 BPS LON/NY")
    print("  SL=5 BPS, Add at PTQ+10BPS, TP=18 BPS, 90/10 runner")
    print("=" * 60)

    con = connect(DB_PATH)
    df_1m_full, df_1m_rth = load_1m(con, TABLE)
    trading_days = df_1m_rth['trade_date'].nunique()

    print("[1b] Resampling full-day data ...")
    df_5m  = resample(df_1m_full, 5,  '5min')
    df_15m = resample(df_1m_full, 15, '15min')

    print("[1c] Converting to numpy ...")
    m1_arrs  = df_1m_to_arrays(df_1m_full)
    arrs_5m  = df_to_arrays(df_5m)
    arrs_15m = df_to_arrays(df_15m)

    print("[1d] Precomputing caches ...")
    time_levels_cache = precompute_time_levels(m1_arrs)
    hr_range_cache    = precompute_hourly_ranges(m1_arrs)

    # Detect setups
    all_rows, pending = detect_q3_setups(
        m1_arrs, arrs_5m, arrs_15m,
        time_levels_cache, hr_range_cache,
        cycle_defs=CYCLE_DEFS_7_15)

    # Override stop to 5 BPS for all trades
    print(f"[2b] Setting 5 BPS stops for {len(pending)} trades ...")
    hrs = m1_arrs['hr']
    filtered_pending = []
    for pend in pending:
        row = all_rows[pend['row_idx']]
        entry_price = row['entry_price']
        direction = row['direction']

        sl_dist = entry_price * SL_BPS / 10000.0
        if direction == 'LONG':
            pend['stop_price'] = entry_price - sl_dist
        else:
            pend['stop_price'] = entry_price + sl_dist

        row['stop_price'] = round(pend['stop_price'], 2)
        row['risk_pts'] = round(sl_dist, 2)
        row['base_risk'] = row['risk_pts']

        # $225 max risk cap
        if sl_dist > MAX_RISK_PTS_CAP:
            row['rejected_by'] = 'RISK_OVER_CAP'
            row['outcome'] = 'INVALID'
            continue

        # Set target
        tp_dist = entry_price * TP_BPS / 10000.0
        if direction == 'LONG':
            row['target_price'] = round(entry_price + tp_dist, 2)
            pend['target_price'] = entry_price + tp_dist
        else:
            row['target_price'] = round(entry_price - tp_dist, 2)
            pend['target_price'] = entry_price - tp_dist

        filtered_pending.append(pend)

    print(f"   {len(filtered_pending)} trades after risk filter")

    # Resolve with pyramid logic
    print(f"[3] Resolving {len(filtered_pending)} trades (pyramid) ...")
    results = resolve_pyramid(m1_arrs, filtered_pending)

    for i, (outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r) in enumerate(results):
        row_idx = filtered_pending[i]['row_idx']
        row = all_rows[row_idx]
        row['outcome']       = outcome
        row['r']             = net_r
        row['mae_pct']       = mae_pct
        row['mfe_pct']       = mfe_pct
        row['tp1_hit']       = tp1_hit
        row['runner_exit_r'] = runner_exit_r
        hr_rng = filtered_pending[i]['hour_range_pts']
        entry_p = row['entry_price']
        if hr_rng > 0 and entry_p > 0:
            row['mae_pct_hr'] = round(mae_pct / 100.0 * entry_p / hr_rng * 100, 4)
            row['mfe_pct_hr'] = round(mfe_pct / 100.0 * entry_p / hr_rng * 100, 4)

    # Build stats
    print("[4] Building statistics ...")
    df_all = pd.DataFrame(all_rows)
    stats = build_model_stats(df_all, trading_days, TABLE)
    stats['meta']['profile_key'] = PROFILE_KEY
    stats['meta']['model_label'] = 'Pyramid 5/18 BPS LON/NY'

    # Merge into existing JSON
    print("[5] Merging into existing results ...")
    existing = {}
    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            existing = json.load(f)

    if 'Q3_INVERSE' not in existing:
        existing['Q3_INVERSE'] = {'profiles': {}}
    existing['Q3_INVERSE']['profiles'][PROFILE_KEY] = stats

    with open(OUT_PATH, 'w') as f:
        json.dump(existing, f, indent=2, default=str)

    # Summary
    meta = stats.get('meta', {})
    rs = stats.get('risk_stats', {})
    print(f"\n{'='*60}")
    print(f"  Pyramid 5/18 BPS LON/NY")
    print(f"  Date Range:     {meta.get('date_range', '?')}")
    print(f"  Trading Days:   {meta.get('trading_days', '?')}")
    print(f"  Total Setups:   {meta.get('total_raw', '?')}")
    print(f"  WIN/LOSS:       {meta.get('total_wl', '?')}")
    print(f"  Win Rate:       {meta.get('win_rate', 0):.1%}")
    print(f"  EV/Trade:       {meta.get('ev_per_trade', 0):.3f}R")
    print(f"  Profit Factor:  {meta.get('profit_factor', 0):.2f}")
    print(f"  Sharpe:         {rs.get('sharpe', '?')}")
    print(f"  Total P&L:      ${rs.get('total_pnl_usd', 0):,.2f}")
    print(f"  Max Drawdown:   {rs.get('max_dd_pct', 0):.1f}%")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
