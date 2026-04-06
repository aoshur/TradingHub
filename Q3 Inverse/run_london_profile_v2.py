#!/usr/bin/env python3
"""
Profile 3 (Updated): "London to Pre-Market NY"
  - Cycles 7-11
  - Stop: Swing high/low nearest FVG
  - At P10 MFE: move stop to BE (Protect the Queen)
  - TP1: TMSO — 70% exits. Skip trade if TMSO is behind entry.
  - Runner: 30% targets NYO (07:30 open) with BE stop. If NYO behind entry → hold to 09:45
  - Hard exit: 09:45 ET flat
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

CYCLE_DEFS_LONDON = [c for c in ALL_CYCLE_DEFS if c['num'] in (7, 8, 9, 10, 11)]
PROFILE_KEY = 'london_pre_ny'


def resolve_london_v2(m1_arrs, pending, time_levels_cache):
    """
    London Profile V2:
      - Stop: swing high/low (already set in pending)
      - At P10 MFE (0.10% of winners MFE): move stop to BE
      - TP1: TMSO — 70% exits
      - Runner: 30% targets NYO (07:30 open) with BE stop
      - Hard exit: 09:45 ET
      - Skip trade if TMSO is behind entry

    Returns list of (outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r)
    """
    ts_ns  = m1_arrs['ts_ns']
    highs  = m1_arrs['high']
    lows   = m1_arrs['low']
    closes = m1_arrs['close']
    hrs    = m1_arrs['hr']
    mns    = m1_arrs['mn']
    N      = len(ts_ns)

    # P10 MFE threshold — approximate from previous runs (~0.19% of entry)
    P10_MFE_PCT = 0.19

    results = []
    for e in pending:
        entry_price = e['entry_price']
        stop_price  = e['stop_price']
        direction   = e['direction']
        eod_idx     = e['eod_idx']  # already set to 09:45
        date_str    = e.get('date_str', '')
        cycle_num   = e.get('cycle_num', 0)

        risk = abs(entry_price - stop_price)
        if risk < MIN_RISK_PTS or risk > MAX_RISK_PTS:
            results.append(('INVALID', 0.0, 0.0, 0.0, False, 0.0))
            continue

        # Get TMSO and NYO for this trade
        tl_key = (date_str, cycle_num)
        tl = time_levels_cache.get(tl_key, {})
        tmso = tl.get('tmso')
        nyo  = tl.get('nyo')  # NY Open 07:30

        # Skip if TMSO is behind entry
        if tmso is None:
            results.append(('INVALID', 0.0, 0.0, 0.0, False, 0.0))
            continue
        if direction == 'LONG' and tmso <= entry_price:
            results.append(('INVALID', 0.0, 0.0, 0.0, False, 0.0))
            continue
        if direction == 'SHORT' and tmso >= entry_price:
            results.append(('INVALID', 0.0, 0.0, 0.0, False, 0.0))
            continue

        # NYO target for runner — if behind entry, runner just holds to 09:45
        nyo_valid = False
        if nyo is not None:
            if direction == 'LONG' and nyo > entry_price:
                nyo_valid = True
            elif direction == 'SHORT' and nyo < entry_price:
                nyo_valid = True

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

        # P10 MFE level for BE trigger
        p10_dist = entry_price * P10_MFE_PCT / 100.0

        # Bar-by-bar simulation
        be_active = False
        tp1_hit = False
        net_r = 0.0
        runner_exit_r = 0.0
        size = 1.0

        for bi in range(len(h)):
            bar_h = h[bi]
            bar_l = l[bi]

            # Check stop / BE
            if be_active:
                be_hit = (direction == 'LONG' and bar_l <= entry_price) or \
                         (direction == 'SHORT' and bar_h >= entry_price)
                if be_hit:
                    net_r += 0.0  # remaining exits at BE
                    size = 0.0
                    break
            else:
                sl_hit = (direction == 'LONG' and bar_l <= stop_price) or \
                         (direction == 'SHORT' and bar_h >= stop_price)
                if sl_hit:
                    net_r = -1.0
                    size = 0.0
                    break

            # Check P10 MFE — activate BE (Protect the Queen)
            if not be_active:
                p10_hit = (direction == 'LONG' and bar_h >= entry_price + p10_dist) or \
                          (direction == 'SHORT' and bar_l <= entry_price - p10_dist)
                if p10_hit:
                    be_active = True

            # Check TMSO target — 70% exits
            if not tp1_hit:
                tmso_hit = (direction == 'LONG' and bar_h >= tmso) or \
                           (direction == 'SHORT' and bar_l <= tmso)
                if tmso_hit:
                    tp1_hit = True
                    tmso_r = abs(tmso - entry_price) / risk
                    net_r += 0.70 * tmso_r
                    size = 0.30  # runner remains

                    # Check if NYO is hit in remaining bars
                    if nyo_valid:
                        for bj in range(bi + 1, len(h)):
                            rbar_h = h[bj]
                            rbar_l = l[bj]

                            # BE check on runner
                            if be_active:
                                rbe = (direction == 'LONG' and rbar_l <= entry_price) or \
                                      (direction == 'SHORT' and rbar_h >= entry_price)
                                if rbe:
                                    runner_exit_r = 0.0
                                    size = 0.0
                                    break

                            # NYO target
                            nyo_hit = (direction == 'LONG' and rbar_h >= nyo) or \
                                      (direction == 'SHORT' and rbar_l <= nyo)
                            if nyo_hit:
                                runner_exit_r = abs(nyo - entry_price) / risk
                                net_r += 0.30 * runner_exit_r
                                size = 0.0
                                break

                    # If runner still open after NYO scan
                    if size > 0.001:
                        # Mark to market at last bar (09:45 exit)
                        last_close = closes[min(start + len(h) - 1, N - 1)]
                        if direction == 'LONG':
                            runner_exit_r = (last_close - entry_price) / risk
                        else:
                            runner_exit_r = (entry_price - last_close) / risk
                        if be_active:
                            runner_exit_r = max(0.0, runner_exit_r)
                        runner_exit_r = round(float(runner_exit_r), 3)
                        net_r += 0.30 * runner_exit_r
                        size = 0.0
                    break  # done after TP1

        # If no TP1 and still holding — 09:45 hard exit
        if size > 0.001:
            last_close = closes[min(start + len(h) - 1, N - 1)]
            if direction == 'LONG':
                exit_r = (last_close - entry_price) / risk
            else:
                exit_r = (entry_price - last_close) / risk
            if be_active:
                exit_r = max(0.0, exit_r)
            net_r += size * exit_r

        net_r = round(float(net_r), 3)

        if tp1_hit:
            outcome = 'WIN'
        elif net_r <= -0.95:
            outcome = 'LOSS'
        elif be_active and net_r >= -0.05:
            outcome = 'EXPIRED'  # BE protected, small exit
        else:
            outcome = 'LOSS' if net_r < 0 else 'EXPIRED'

        results.append((outcome, net_r, mae_pct, mfe_pct, tp1_hit, round(runner_exit_r, 3)))

    return results


def main():
    print("=" * 60)
    print("  Profile 3 (V2): London to Pre-Market NY")
    print("  Swing SL, PTQ at P10, TP TMSO 70%, Runner NYO 30%")
    print("  Hard exit 09:45, skip if TMSO behind entry")
    print("=" * 60)

    con = connect(DB_PATH)
    df_1m_full, df_1m_rth = load_1m(con, TABLE)
    trading_days = df_1m_rth['trade_date'].nunique()

    print("[1b] Resampling full-day data ...")
    df_5m  = resample(df_1m_full, 5, '5min')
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
        cycle_defs=CYCLE_DEFS_LONDON)

    hrs = m1_arrs['hr']
    mns = m1_arrs['mn']

    # Recompute swing stops + hard exit at 09:45 + attach date/cycle for TMSO lookup
    print(f"[2b] Setting swing stops + 09:45 hard exit for {len(pending)} trades ...")
    for pend in pending:
        row = all_rows[pend['row_idx']]
        direction   = row['direction']
        entry_price = row['entry_price']

        # Swing-based stop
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

        # Hard exit at 09:45 ET
        entry_idx = int(np.searchsorted(m1_arrs['ts_ns'], pend['entry_ts_ns'], side='left'))
        d_mask = np.array([str(d)[:10] == row['date'] for d in m1_arrs['trade_date']])
        d_indices = np.where(d_mask)[0]
        day_start = int(d_indices[0]) if len(d_indices) else entry_idx - 60
        day_end   = int(d_indices[-1]) + 1 if len(d_indices) else entry_idx + 480

        hard_exit_idx = None
        for j in range(entry_idx, day_end):
            jh = int(hrs[j])
            jm = int(mns[j])
            if jh > 9 or (jh == 9 and jm >= 45):
                hard_exit_idx = j
                break
        pend['eod_idx'] = hard_exit_idx if hard_exit_idx else day_end - 1

        # Attach date/cycle for TMSO/NYO lookup
        pend['date_str'] = row['date']
        pend['cycle_num'] = row['cycle_num']

    # Resolve
    print(f"[3] Resolving {len(pending)} trades (London V2) ...")
    results = resolve_london_v2(m1_arrs, pending, time_levels_cache)

    # Merge results
    valid_count = 0
    for i, (outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r) in enumerate(results):
        row_idx = pending[i]['row_idx']
        row = all_rows[row_idx]
        if outcome == 'INVALID' and row.get('rejected_by', '') == '':
            row['rejected_by'] = 'TMSO_BEHIND'
        row['outcome']       = outcome
        row['r']             = net_r
        row['mae_pct']       = mae_pct
        row['mfe_pct']       = mfe_pct
        row['tp1_hit']       = tp1_hit
        row['runner_exit_r'] = runner_exit_r
        if outcome != 'INVALID':
            valid_count += 1
        hr_rng = pending[i]['hour_range_pts']
        entry_p = row['entry_price']
        if hr_rng > 0 and entry_p > 0:
            row['mae_pct_hr'] = round(mae_pct / 100.0 * entry_p / hr_rng * 100, 4)
            row['mfe_pct_hr'] = round(mfe_pct / 100.0 * entry_p / hr_rng * 100, 4)

    print(f"   {valid_count} valid trades (after TMSO filter)")

    # Build stats
    print("[4] Building statistics ...")
    df_all = pd.DataFrame(all_rows)
    stats = build_model_stats(df_all, trading_days, TABLE)
    stats['meta']['profile_key'] = PROFILE_KEY
    stats['meta']['model_label'] = 'London to Pre-Market NY (V2)'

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
    print(f"  London to Pre-Market NY (V2)")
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
