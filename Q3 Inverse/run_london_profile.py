#!/usr/bin/env python3
"""
Run ONLY the "London to Pre-Market NY" profile and merge into existing results JSON.
Cycles 7-11, swing stop, hierarchy TP, 70/30 split, hard exit 09:45 ET.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import time as dt_time

# Import everything from the main engine
from q3_inverse_backtest import (
    connect, load_1m, resample, df_to_arrays, df_1m_to_arrays,
    precompute_time_levels, precompute_hourly_ranges,
    detect_q3_setups, resolve_outcomes_structural,
    compute_target_hierarchy, detect_fvgs_htf, find_pivots,
    build_model_stats, ALL_CYCLE_DEFS, CYCLE_LABELS,
    DB_PATH, OUT_PATH, TABLE,
    MIN_RISK_PTS, MAX_RISK_PTS,
)

# London to Pre-Market NY: Cycles 7-11
CYCLE_DEFS_LONDON = [c for c in ALL_CYCLE_DEFS if c['num'] in (7, 8, 9, 10, 11)]

PROFILE_KEY = 'london_pre_ny'


def main():
    print("=" * 60)
    print("  London to Pre-Market NY — Cycles 7-11")
    print("  Swing stop, hierarchy TP, 70/30 split, 09:45 hard exit")
    print("=" * 60)

    con = connect(DB_PATH)
    df_1m_full, df_1m_rth = load_1m(con, TABLE)
    trading_days = df_1m_rth['trade_date'].nunique()

    # Need full-day data for London cycles starting at 03:45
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

    # Detect setups with London cycles only
    all_rows, pending = detect_q3_setups(
        m1_arrs, arrs_5m, arrs_15m,
        time_levels_cache, hr_range_cache,
        cycle_defs=CYCLE_DEFS_LONDON)

    # Recompute swing stops + hierarchy targets
    print(f"[2b] Recomputing swing stops + hierarchy targets for {len(pending)} trades ...")
    hrs = m1_arrs['hr']
    mns = m1_arrs['mn']

    for i, pend in enumerate(pending):
        row = all_rows[pend['row_idx']]
        direction   = row['direction']
        entry_price = row['entry_price']
        leg_high    = row.get('leg_high')
        leg_low     = row.get('leg_low')

        # Swing-based stop — nearest swing high/low to FVG formation
        fvg_sh = row.get('fvg_swing_high')
        fvg_sl = row.get('fvg_swing_low')
        if direction == 'SHORT' and fvg_sh is not None:
            pend['stop_price'] = fvg_sh
            row['stop_price']  = round(fvg_sh, 2)
        elif direction == 'LONG' and fvg_sl is not None:
            pend['stop_price'] = fvg_sl
            row['stop_price']  = round(fvg_sl, 2)

        row['risk_pts']  = round(abs(entry_price - pend['stop_price']), 2)
        row['base_risk'] = row['risk_pts']

        # Hard exit at 09:45 ET instead of EOD
        entry_idx = int(np.searchsorted(m1_arrs['ts_ns'], pend['entry_ts_ns'], side='left'))
        d_mask = np.array([str(d)[:10] == row['date'] for d in m1_arrs['trade_date']])
        d_indices = np.where(d_mask)[0]
        day_start = int(d_indices[0]) if len(d_indices) else entry_idx - 60
        day_end   = int(d_indices[-1]) + 1 if len(d_indices) else entry_idx + 480

        # Find 09:45 bar for hard exit
        hard_exit_idx = None
        for j in range(entry_idx, day_end):
            jh = int(hrs[j])
            jm = int(mns[j])
            if jh > 9 or (jh == 9 and jm >= 45):
                hard_exit_idx = j
                break
        if hard_exit_idx is not None:
            pend['eod_idx'] = hard_exit_idx
        else:
            pend['eod_idx'] = day_end - 1

        # Hierarchy target
        tl_key = (row['date'], row['cycle_num'])
        tl = time_levels_cache.get(tl_key, {})

        day_ts_start = m1_arrs['ts_ns'][day_start]
        day_ts_end   = m1_arrs['ts_ns'][min(day_end - 1, len(m1_arrs['ts_ns']) - 1)]
        d_fvgs_5m  = detect_fvgs_htf(arrs_5m, day_ts_start, day_ts_end)
        d_fvgs_15m = detect_fvgs_htf(arrs_15m, day_ts_start, day_ts_end)

        targets = compute_target_hierarchy(
            m1_arrs, entry_idx, direction, entry_price,
            tl, d_fvgs_5m, d_fvgs_15m, day_start, day_end)

        if targets:
            pend['target_price'] = targets[0][0]
            row['target_price']  = round(targets[0][0], 2)
            row['target_type']   = targets[0][1]
        else:
            tmso = tl.get('tmso')
            if tmso and ((direction == 'LONG' and tmso > entry_price) or
                         (direction == 'SHORT' and tmso < entry_price)):
                pend['target_price'] = tmso
                row['target_price']  = round(tmso, 2)
                row['target_type']   = 'tmso_fallback'
            else:
                risk = abs(entry_price - pend['stop_price'])
                tp_fb = entry_price + risk if direction == 'LONG' else entry_price - risk
                pend['target_price'] = tp_fb
                row['target_price']  = round(tp_fb, 2)
                row['target_type']   = '1r_fallback'

    # Collect entry indices for next-Q3 runner logic
    entry_indices = []
    for pend in pending:
        idx = int(np.searchsorted(m1_arrs['ts_ns'], pend['entry_ts_ns'], side='left'))
        entry_indices.append(idx)

    # Resolve with 70/30 split (modify the structural resolver call)
    # The structural resolver uses 60/40 by default — we need to patch net_r calc
    print(f"[3] Resolving {len(pending)} trades (70/30, 09:45 hard exit) ...")
    results = resolve_outcomes_structural(m1_arrs, pending, entry_indices)

    # Re-compute net_r with 70/30 split instead of 60/40
    patched_results = []
    for (outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r) in results:
        if outcome == 'WIN' and tp1_hit:
            # Reverse-engineer tp1_r from the 60/40 formula: net_r = 0.60*tp1_r + 0.40*runner_exit_r
            # tp1_r = (net_r - 0.40*runner_exit_r) / 0.60
            tp1_r = (net_r - 0.40 * runner_exit_r) / 0.60 if net_r != 0 else 0
            # Recompute with 70/30
            new_net_r = round(0.70 * tp1_r + 0.30 * runner_exit_r, 3)
            patched_results.append((outcome, new_net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r))
        else:
            patched_results.append((outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r))

    # Merge results into all_rows
    for i, (outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r) in enumerate(patched_results):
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

    # Build stats
    print("[4] Building statistics ...")
    df_all = pd.DataFrame(all_rows)
    stats = build_model_stats(df_all, trading_days, TABLE)

    # Override meta fields for this profile
    stats['meta']['profile_key'] = PROFILE_KEY
    stats['meta']['model_label'] = 'London to Pre-Market NY'

    # Load existing JSON and merge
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
    rs   = stats.get('risk_stats', {})
    print(f"\n{'='*60}")
    print(f"  London to Pre-Market NY")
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
