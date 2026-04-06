#!/usr/bin/env python3
"""
Profile 7: "Boundary Retest Pyramid LON/NY"
  - Cycles 7-15
  - Entry: IFVG boundary retest (not 50% midpoint)
  - SL: 46 BPS from entry
  - Pyramid: 50% entry, +25% at 50 BPS, +25% at 60 BPS → BE on all
  - TP1: P50 of survivors (70% off)
  - TP2: P60 of survivors (20% off)
  - TP3: P75 of survivors (10% off)
  - $250 initial risk (entry size × SL)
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
)

CYCLE_DEFS_7_15 = ALL_CYCLE_DEFS
PROFILE_KEY = 'boundary_pyramid_lon_ny'

SL_BPS = 46


def resolve_pyramid_46(m1_arrs, pending):
    """
    Pyramid with 46 BPS stop, boundary entry.
    - 50% size entry
    - Add 25% at 50 BPS, BE on all
    - Add 25% at 60 BPS, BE on all
    - TP1 at tp1_level: 70% exits
    - TP2 at tp2_level: 20% exits
    - TP3 at tp3_level: 10% exits
    - Losers: -0.5R (50% size × 1R)
    """
    ts_ns  = m1_arrs['ts_ns']
    highs  = m1_arrs['high']
    lows   = m1_arrs['low']
    closes = m1_arrs['close']
    N      = len(ts_ns)

    ADD1_BPS = 50
    ADD2_BPS = 60

    results = []
    for e in pending:
        entry_price = e['entry_price']
        stop_price  = e['stop_price']
        direction   = e['direction']
        eod_idx     = e['eod_idx']
        tp1_price   = e.get('tp1_price')
        tp2_price   = e.get('tp2_price')
        tp3_price   = e.get('tp3_price')

        sl_dist = abs(entry_price - stop_price)
        if sl_dist < 0.25:
            results.append(('INVALID', 0.0, 0.0, 0.0, False, 0.0))
            continue

        # Add levels
        add1_dist = entry_price * ADD1_BPS / 10000.0
        add2_dist = entry_price * ADD2_BPS / 10000.0

        if direction == 'LONG':
            add1_price = entry_price + add1_dist
            add2_price = entry_price + add2_dist
        else:
            add1_price = entry_price - add1_dist
            add2_price = entry_price - add2_dist

        start = int(np.searchsorted(ts_ns, e['entry_ts_ns'], side='right'))
        end   = min(start + OUTCOME_MAX_BARS, N)
        if eod_idx is not None and eod_idx < end:
            end = eod_idx + 1
        if start >= N or start >= end:
            results.append(('EXPIRED', 0.0, 0.0, 0.0, False, 0.0))
            continue

        h = highs[start:end]
        l = lows[start:end]

        # MAE / MFE
        if direction == 'LONG':
            mae_pct = round(float(max(0.0, entry_price - l.min()) / entry_price * 100), 4)
            mfe_pct = round(float(max(0.0, h.max() - entry_price) / entry_price * 100), 4)
        else:
            mae_pct = round(float(max(0.0, h.max() - entry_price) / entry_price * 100), 4)
            mfe_pct = round(float(max(0.0, entry_price - l.min()) / entry_price * 100), 4)

        # Bar-by-bar
        size = 0.50
        be_active = False
        add1_done = False
        add2_done = False
        tp1_hit = False
        tp2_hit = False
        tp3_hit = False
        net_r = 0.0
        runner_exit_r = 0.0

        for bi in range(len(h)):
            bar_h = h[bi]
            bar_l = l[bi]

            # Stop / BE check
            if be_active:
                be_hit = (direction == 'LONG' and bar_l <= entry_price) or \
                         (direction == 'SHORT' and bar_h >= entry_price)
                if be_hit:
                    size = 0.0
                    break
            else:
                sl_hit = (direction == 'LONG' and bar_l <= stop_price) or \
                         (direction == 'SHORT' and bar_h >= stop_price)
                if sl_hit:
                    net_r = -size  # -0.5R at entry size
                    size = 0.0
                    break

            # Add 1 at 50 BPS
            if not add1_done:
                a1 = (direction == 'LONG' and bar_h >= add1_price) or \
                     (direction == 'SHORT' and bar_l <= add1_price)
                if a1:
                    size += 0.25
                    add1_done = True
                    be_active = True

            # Add 2 at 60 BPS
            if add1_done and not add2_done:
                a2 = (direction == 'LONG' and bar_h >= add2_price) or \
                     (direction == 'SHORT' and bar_l <= add2_price)
                if a2:
                    size += 0.25
                    add2_done = True

            # TP1 — 70% of current size
            if not tp1_hit and tp1_price:
                t1 = (direction == 'LONG' and bar_h >= tp1_price) or \
                     (direction == 'SHORT' and bar_l <= tp1_price)
                if t1:
                    tp1_hit = True
                    tp1_r = abs(tp1_price - entry_price) / sl_dist
                    exit_size = size * 0.70
                    net_r += exit_size * tp1_r
                    size -= exit_size

            # TP2 — 20/(20+10) = 66.7% of remaining
            if tp1_hit and not tp2_hit and tp2_price:
                t2 = (direction == 'LONG' and bar_h >= tp2_price) or \
                     (direction == 'SHORT' and bar_l <= tp2_price)
                if t2:
                    tp2_hit = True
                    tp2_r = abs(tp2_price - entry_price) / sl_dist
                    exit_size = size * (2.0 / 3.0)  # 20 out of remaining 30
                    net_r += exit_size * tp2_r
                    size -= exit_size

            # TP3 — remaining
            if tp2_hit and not tp3_hit and tp3_price:
                t3 = (direction == 'LONG' and bar_h >= tp3_price) or \
                     (direction == 'SHORT' and bar_l <= tp3_price)
                if t3:
                    tp3_hit = True
                    tp3_r = abs(tp3_price - entry_price) / sl_dist
                    net_r += size * tp3_r
                    size = 0.0
                    break

            if size <= 0.001:
                break

        # EOD exit for remaining
        if size > 0.001:
            last_close = closes[min(start + len(h) - 1, N - 1)]
            if direction == 'LONG':
                exit_r = (last_close - entry_price) / sl_dist
            else:
                exit_r = (entry_price - last_close) / sl_dist
            if be_active:
                exit_r = max(0.0, exit_r)
            runner_exit_r = round(float(exit_r), 3)
            net_r += size * exit_r
            size = 0.0

        net_r = round(float(net_r), 3)
        outcome = 'WIN' if tp1_hit else ('LOSS' if net_r <= -0.45 else 'EXPIRED')

        results.append((outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r))

    return results


def main():
    print("=" * 60)
    print("  Profile 7: Boundary Retest Pyramid LON/NY")
    print("  Entry=IFVG boundary, SL=46 BPS, Pyramid, TP=P50/P60/P75")
    print("=" * 60)

    con = connect(DB_PATH)
    df_1m_full, df_1m_rth = load_1m(con, TABLE)
    trading_days = df_1m_rth['trade_date'].nunique()

    print("[1b] Resampling ...")
    df_5m  = resample(df_1m_full, 5, '5min')
    df_15m = resample(df_1m_full, 15, '15min')

    print("[1c] Numpy ...")
    m1_arrs  = df_1m_to_arrays(df_1m_full)
    arrs_5m  = df_to_arrays(df_5m)
    arrs_15m = df_to_arrays(df_15m)

    print("[1d] Caches ...")
    time_levels_cache = precompute_time_levels(m1_arrs)
    hr_range_cache    = precompute_hourly_ranges(m1_arrs)

    # Detect with boundary entry
    all_rows, pending = detect_q3_setups(
        m1_arrs, arrs_5m, arrs_15m,
        time_levels_cache, hr_range_cache,
        cycle_defs=CYCLE_DEFS_7_15,
        entry_mode='boundary')

    # Set 46 BPS stops
    print(f"[2b] Setting 46 BPS stops for {len(pending)} trades ...")
    hrs = m1_arrs['hr']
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

    # First pass to compute MFE percentiles of survivors
    print("[2c] Computing survivor MFE percentiles ...")
    sl_pct_check = SL_BPS / 100  # 0.46%

    # Quick check: which trades survive
    from q3_inverse_backtest import resolve_outcomes_q3
    quick_results = resolve_outcomes_q3(m1_arrs, pending)

    # Get MFE of survivors (trades that don't hit SL)
    survivor_mfes = []
    for i, (outcome, net_r, mae_pct, mfe_pct, tp1_hit, rr) in enumerate(quick_results):
        row = all_rows[pending[i]['row_idx']]
        row_mae = mae_pct
        if row_mae < sl_pct_check and mfe_pct > 0:
            survivor_mfes.append(mfe_pct)

    if len(survivor_mfes) > 20:
        survivor_mfes.sort()
        arr = np.array(survivor_mfes)
        tp1_pct = float(np.percentile(arr, 50))  # P50
        tp2_pct = float(np.percentile(arr, 60))  # P60
        tp3_pct = float(np.percentile(arr, 75))  # P75
    else:
        tp1_pct = 0.72
        tp2_pct = 0.88
        tp3_pct = 1.23

    print(f"   Survivor MFE: P50={tp1_pct:.4f}% P60={tp2_pct:.4f}% P75={tp3_pct:.4f}%")
    print(f"   In BPS: P50={tp1_pct*100:.1f} P60={tp2_pct*100:.1f} P75={tp3_pct*100:.1f}")

    # Set TP levels for each trade
    for pend in pending:
        row = all_rows[pend['row_idx']]
        entry_price = row['entry_price']
        direction = row['direction']

        tp1_dist = entry_price * tp1_pct / 100.0
        tp2_dist = entry_price * tp2_pct / 100.0
        tp3_dist = entry_price * tp3_pct / 100.0

        if direction == 'LONG':
            pend['tp1_price'] = entry_price + tp1_dist
            pend['tp2_price'] = entry_price + tp2_dist
            pend['tp3_price'] = entry_price + tp3_dist
        else:
            pend['tp1_price'] = entry_price - tp1_dist
            pend['tp2_price'] = entry_price - tp2_dist
            pend['tp3_price'] = entry_price - tp3_dist

        row['target_price'] = round(pend['tp1_price'], 2)

    # Resolve with pyramid
    print(f"[3] Resolving {len(pending)} trades (pyramid 46 BPS) ...")
    results = resolve_pyramid_46(m1_arrs, pending)

    for i, (outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r) in enumerate(results):
        row_idx = pending[i]['row_idx']
        row = all_rows[row_idx]
        row['outcome']       = outcome
        row['r']             = net_r
        row['mae_pct']       = mae_pct
        row['mfe_pct']       = mfe_pct
        row['tp1_hit']       = tp1_hit
        row['runner_exit_r'] = runner_exit_r
        hr_rng = pending[i]['hour_range_pts']
        entry_p = row['entry_price']
        if hr_rng > 0 and entry_p > 0:
            row['mae_pct_hr'] = round(mae_pct / 100.0 * entry_p / hr_rng * 100, 4)
            row['mfe_pct_hr'] = round(mfe_pct / 100.0 * entry_p / hr_rng * 100, 4)

    print("[4] Building statistics ...")
    df_all = pd.DataFrame(all_rows)
    stats = build_model_stats(df_all, trading_days, TABLE)
    stats['meta']['profile_key'] = PROFILE_KEY
    stats['meta']['model_label'] = 'Boundary Retest Pyramid LON/NY'
    stats['meta']['entry_mode'] = 'boundary'
    stats['meta']['sl_bps'] = SL_BPS
    stats['meta']['tp_levels_pct'] = {'p50': tp1_pct, 'p60': tp2_pct, 'p75': tp3_pct}

    # Merge
    print("[5] Merging ...")
    existing = {}
    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            existing = json.load(f)
    if 'Q3_INVERSE' not in existing:
        existing['Q3_INVERSE'] = {'profiles': {}}
    existing['Q3_INVERSE']['profiles'][PROFILE_KEY] = stats
    with open(OUT_PATH, 'w') as f:
        json.dump(existing, f, indent=2, default=str)

    meta = stats.get('meta', {})
    rs = stats.get('risk_stats', {})
    print(f"\n{'='*60}")
    print(f"  Boundary Retest Pyramid LON/NY")
    print(f"  Entry: IFVG boundary | SL: {SL_BPS} BPS | Pyramid 50/25/25")
    print(f"  TP1(P50): {tp1_pct:.3f}% | TP2(P60): {tp2_pct:.3f}% | TP3(P75): {tp3_pct:.3f}%")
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
