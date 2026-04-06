#!/usr/bin/env python3
"""
Run Profiles 4 and 5 ONLY, merge into existing q3_inverse_results.json.

Profile 4: "$ Risk Structural LON/NY w BPS"
  - Cycles 7-15, swing stop, $225 max risk (112.5 pts), exclude if over
  - TP: MFE percentile scaling (P10=50%, P20=25%, P50=15%, P80=10%)
  - After P10: BE stop on entire remaining position
  - Runner exits at next Q3 setup or EOD

Profile 5: "Structural Based Stop LON/NY w MFE TPs"
  - Cycles 7-15, swing stop (no cap)
  - TP: same MFE percentile scaling
  - After P10: BE stop on entire remaining position
  - Runner holds to EOD only (no exit for new Q3)
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

from q3_inverse_backtest import (
    connect, load_1m, resample, df_to_arrays, df_1m_to_arrays,
    precompute_time_levels, precompute_hourly_ranges,
    detect_q3_setups, compute_target_hierarchy, detect_fvgs_htf, find_pivots,
    build_model_stats, ALL_CYCLE_DEFS, CYCLE_LABELS,
    DB_PATH, OUT_PATH, TABLE,
    MIN_RISK_PTS, MAX_RISK_PTS, OUTCOME_MAX_BARS,
)

CYCLE_DEFS_7_15 = ALL_CYCLE_DEFS  # cycles 7-15
MAX_RISK_DOLLARS = 225.0
POINT_VALUE = 2.0
MAX_RISK_PTS_P4 = MAX_RISK_DOLLARS / POINT_VALUE  # 112.5 pts


def resolve_outcomes_mfe_scaling(m1_arrs, pending, mfe_percentiles,
                                 next_q3_indices=None, runner_to_eod=False):
    """
    MFE percentile-based scaling exit:
      P10 MFE → 50% exit
      P20 MFE → 25% exit
      P50 MFE → 15% exit
      P80 MFE → 10% exit
    After P10 hit: BE stop on entire remaining position.
    Runner exits at next Q3 (if next_q3_indices) or EOD.
    If runner_to_eod=True, runner holds to EOD regardless of next Q3.

    Returns list of (outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r).
    """
    ts_ns  = m1_arrs['ts_ns']
    highs  = m1_arrs['high']
    lows   = m1_arrs['low']
    closes = m1_arrs['close']
    N      = len(ts_ns)

    q3_arr = np.array(sorted(next_q3_indices)) if next_q3_indices else np.array([], dtype=int)

    # MFE target levels (as % of entry price)
    p10_mfe = mfe_percentiles.get('p10', 0.05)
    p20_mfe = mfe_percentiles.get('p20', 0.08)
    p50_mfe = mfe_percentiles.get('p50', 0.15)
    p80_mfe = mfe_percentiles.get('p80', 0.30)

    results = []
    for e in pending:
        entry_price  = e['entry_price']
        stop_price   = e['stop_price']
        direction    = e['direction']
        eod_idx      = e['eod_idx']

        risk = abs(entry_price - stop_price)
        if risk < MIN_RISK_PTS or risk > MAX_RISK_PTS:
            results.append(('INVALID', 0.0, 0.0, 0.0, False, 0.0))
            continue

        start = int(np.searchsorted(ts_ns, e['entry_ts_ns'], side='right'))
        end   = min(start + OUTCOME_MAX_BARS, N)
        if eod_idx is not None and eod_idx < end:
            end = eod_idx + 1
        if start >= N or start >= end:
            results.append(('EXPIRED', 0.0, 0.0, 0.0, False, 0.0))
            continue

        h = highs[start:end]
        l = lows[start:end]

        # SL detection
        if direction == 'LONG':
            sl_hit_arr = l <= stop_price
        else:
            sl_hit_arr = h >= stop_price
        sl_any = sl_hit_arr.any()
        sl_idx = int(np.argmax(sl_hit_arr)) if sl_any else len(h)

        # MAE / MFE
        if direction == 'LONG':
            mae_pct = round(float(max(0.0, entry_price - l.min()) / entry_price * 100), 4)
            mfe_pct = round(float(max(0.0, h.max() - entry_price) / entry_price * 100), 4)
        else:
            mae_pct = round(float(max(0.0, h.max() - entry_price) / entry_price * 100), 4)
            mfe_pct = round(float(max(0.0, entry_price - l.min()) / entry_price * 100), 4)

        # Compute TP levels in price
        tp_levels = []
        for pct_val, size in [(p10_mfe, 0.50), (p20_mfe, 0.25), (p50_mfe, 0.15), (p80_mfe, 0.10)]:
            dist = entry_price * pct_val / 100.0
            if direction == 'LONG':
                tp_levels.append((entry_price + dist, size))
            else:
                tp_levels.append((entry_price - dist, size))

        # Bar-by-bar scan
        remaining = 1.0
        total_r = 0.0
        tp_idx_reached = -1
        be_active = False
        hit_any_tp = False

        for bi in range(len(h)):
            abs_idx = start + bi
            bar_h = h[bi]
            bar_l = l[bi]

            # Check SL / BE first
            if be_active:
                # BE stop check
                if direction == 'LONG' and bar_l <= entry_price:
                    # BE hit — close all remaining at entry
                    total_r += 0.0  # remaining exits at BE = 0 R contribution
                    remaining = 0.0
                    break
                if direction == 'SHORT' and bar_h >= entry_price:
                    total_r += 0.0
                    remaining = 0.0
                    break
            else:
                # Normal SL check
                if direction == 'LONG' and bar_l <= stop_price:
                    total_r = -1.0
                    remaining = 0.0
                    break
                if direction == 'SHORT' and bar_h >= stop_price:
                    total_r = -1.0
                    remaining = 0.0
                    break

            # Check TP levels
            for ti, (tp_price, tp_size) in enumerate(tp_levels):
                if ti <= tp_idx_reached:
                    continue
                hit = (direction == 'LONG' and bar_h >= tp_price) or \
                      (direction == 'SHORT' and bar_l <= tp_price)
                if hit:
                    tp_r = abs(tp_price - entry_price) / risk
                    actual_size = min(tp_size, remaining)
                    total_r += actual_size * tp_r
                    remaining -= actual_size
                    tp_idx_reached = ti
                    hit_any_tp = True
                    # After P10 (first level), activate BE
                    if ti == 0:
                        be_active = True

            if remaining <= 0.001:
                break

        # Handle remaining position at EOD or next Q3
        if remaining > 0.001:
            # Find exit point
            exit_idx = start + len(h) - 1  # EOD default

            if not runner_to_eod and len(q3_arr) > 0 and hit_any_tp:
                # Find next Q3 setup after current bar
                current_abs = start + min(len(h) - 1, max(0, tp_idx_reached))
                pos = np.searchsorted(q3_arr, current_abs, side='right')
                if pos < len(q3_arr) and q3_arr[pos] < (eod_idx or N):
                    exit_idx = int(q3_arr[pos])

            if exit_idx < N:
                last_close = closes[min(exit_idx, N - 1)]
                if direction == 'LONG':
                    exit_r = (last_close - entry_price) / risk
                else:
                    exit_r = (entry_price - last_close) / risk

                if be_active:
                    exit_r = max(0.0, exit_r)  # BE floor

                total_r += remaining * exit_r

        if not hit_any_tp and total_r <= -0.99:
            outcome = 'LOSS'
            net_r = -1.0
        elif hit_any_tp:
            outcome = 'WIN'
            net_r = round(total_r, 3)
        else:
            outcome = 'EXPIRED'
            net_r = round(total_r, 3)

        results.append((outcome, net_r, mae_pct, mfe_pct, hit_any_tp, 0.0))

    return results


def compute_mfe_percentiles(all_rows):
    """Compute MFE percentiles from winning trades for TP scaling."""
    df = pd.DataFrame(all_rows)
    wins = df[(df['rejected_by'] == '') & (df['outcome'] == 'WIN')]
    mfe_vals = wins['mfe_pct'].dropna()
    mfe_vals = mfe_vals[mfe_vals > 0]
    if len(mfe_vals) < 20:
        # Fallback: use all resolved trades
        resolved = df[(df['rejected_by'] == '') & (df['outcome'].isin(['WIN', 'LOSS']))]
        mfe_vals = resolved['mfe_pct'].dropna()
        mfe_vals = mfe_vals[mfe_vals > 0]
    if len(mfe_vals) < 5:
        return {'p10': 0.05, 'p20': 0.08, 'p50': 0.15, 'p80': 0.30}
    return {
        'p10': round(float(mfe_vals.quantile(0.10)), 4),
        'p20': round(float(mfe_vals.quantile(0.20)), 4),
        'p50': round(float(mfe_vals.quantile(0.50)), 4),
        'p80': round(float(mfe_vals.quantile(0.80)), 4),
    }


def run_profile(profile_key, profile_label, m1_arrs, arrs_5m, arrs_15m,
                time_levels_cache, hr_range_cache, trading_days,
                cycle_defs, max_risk_cap=None, runner_to_eod=False):
    """Run a single MFE-scaling profile."""

    print(f"\n[{profile_key}] Detecting setups ...")
    all_rows, pending = detect_q3_setups(
        m1_arrs, arrs_5m, arrs_15m,
        time_levels_cache, hr_range_cache,
        cycle_defs=cycle_defs)

    hrs = m1_arrs['hr']
    mns = m1_arrs['mn']

    # Recompute swing stops
    print(f"[{profile_key}] Recomputing swing stops for {len(pending)} trades ...")
    filtered_pending = []
    for pend in pending:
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

        risk_pts = abs(entry_price - pend['stop_price'])
        row['risk_pts']  = round(risk_pts, 2)
        row['base_risk'] = row['risk_pts']

        # Profile 4: exclude if risk > 112.5 pts
        if max_risk_cap is not None and risk_pts > max_risk_cap:
            row['rejected_by'] = 'RISK_OVER_CAP'
            row['outcome'] = 'INVALID'
            continue

        filtered_pending.append(pend)

    print(f"[{profile_key}] {len(filtered_pending)} trades after risk filter (was {len(pending)})")

    # First pass: resolve with structural stop to get MFE percentiles from winners
    # We need a quick resolution to know MFE distribution
    print(f"[{profile_key}] First pass — computing MFE percentiles ...")
    from q3_inverse_backtest import resolve_outcomes_structural
    entry_indices = [int(np.searchsorted(m1_arrs['ts_ns'], p['entry_ts_ns'], side='left'))
                     for p in filtered_pending]
    first_pass = resolve_outcomes_structural(m1_arrs, filtered_pending, entry_indices)

    # Temporarily apply results to get MFE percentiles
    for i, (outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r) in enumerate(first_pass):
        row_idx = filtered_pending[i]['row_idx']
        row = all_rows[row_idx]
        row['outcome'] = outcome
        row['r'] = net_r
        row['mae_pct'] = mae_pct
        row['mfe_pct'] = mfe_pct

    mfe_pcts = compute_mfe_percentiles(all_rows)
    print(f"[{profile_key}] MFE percentiles: P10={mfe_pcts['p10']:.4f}% P20={mfe_pcts['p20']:.4f}% P50={mfe_pcts['p50']:.4f}% P80={mfe_pcts['p80']:.4f}%")

    # Reset outcomes for second pass
    for pend in filtered_pending:
        row = all_rows[pend['row_idx']]
        row['outcome'] = ''
        row['r'] = 0.0
        row['mae_pct'] = 0.0
        row['mfe_pct'] = 0.0

    # Second pass: resolve with MFE scaling
    print(f"[{profile_key}] Second pass — MFE scaling resolution ...")
    results = resolve_outcomes_mfe_scaling(
        m1_arrs, filtered_pending, mfe_pcts,
        next_q3_indices=entry_indices if not runner_to_eod else None,
        runner_to_eod=runner_to_eod)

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

    print(f"[{profile_key}] Building statistics ...")
    df_all = pd.DataFrame(all_rows)
    stats = build_model_stats(df_all, trading_days, TABLE)
    stats['meta']['profile_key'] = profile_key
    stats['meta']['model_label'] = profile_label
    stats['meta']['mfe_percentiles'] = mfe_pcts

    meta = stats.get('meta', {})
    rs = stats.get('risk_stats', {})
    print(f"  WR={meta.get('win_rate', 0):.1%}  EV={meta.get('ev_per_trade', 0):.3f}R  "
          f"PF={meta.get('profit_factor', 0):.2f}  N={meta.get('total_wl', 0)}  "
          f"P&L=${rs.get('total_pnl_usd', 0):,.0f}  DD={rs.get('max_dd_pct', 0):.1f}%")

    return stats


def main():
    print("=" * 60)
    print("  Running Profiles 4 and 5 ONLY")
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

    # Profile 4: $ Risk Structural LON/NY w BPS
    stats_p4 = run_profile(
        profile_key='dollar_risk_lon_ny',
        profile_label='$ Risk Structural LON/NY w BPS',
        m1_arrs=m1_arrs, arrs_5m=arrs_5m, arrs_15m=arrs_15m,
        time_levels_cache=time_levels_cache, hr_range_cache=hr_range_cache,
        trading_days=trading_days,
        cycle_defs=CYCLE_DEFS_7_15,
        max_risk_cap=MAX_RISK_PTS_P4,  # 112.5 pts = $225
        runner_to_eod=False,  # runner exits at next Q3 or EOD
    )

    # Profile 5: Structural Based Stop LON/NY w MFE TPs
    stats_p5 = run_profile(
        profile_key='structural_mfe_lon_ny',
        profile_label='Structural Based Stop LON/NY w MFE TPs',
        m1_arrs=m1_arrs, arrs_5m=arrs_5m, arrs_15m=arrs_15m,
        time_levels_cache=time_levels_cache, hr_range_cache=hr_range_cache,
        trading_days=trading_days,
        cycle_defs=CYCLE_DEFS_7_15,
        max_risk_cap=None,  # no cap
        runner_to_eod=True,  # runner holds to EOD only
    )

    # Merge into existing JSON
    print("\n[5] Merging into existing results ...")
    existing = {}
    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            existing = json.load(f)

    if 'Q3_INVERSE' not in existing:
        existing['Q3_INVERSE'] = {'profiles': {}}

    existing['Q3_INVERSE']['profiles']['dollar_risk_lon_ny'] = stats_p4
    existing['Q3_INVERSE']['profiles']['structural_mfe_lon_ny'] = stats_p5

    with open(OUT_PATH, 'w') as f:
        json.dump(existing, f, indent=2, default=str)

    print(f"\n[done] Results merged into {OUT_PATH}")
    print(f"  Profiles in JSON: {list(existing['Q3_INVERSE']['profiles'].keys())}")


if __name__ == '__main__':
    main()
