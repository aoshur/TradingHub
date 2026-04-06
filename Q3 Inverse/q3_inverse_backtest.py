#!/usr/bin/env python3
"""
q3_inverse_backtest.py  —  Q3 Inverse IFVG Statistical Engine v1.0
===================================================================
Detects Inverse Fair Value Gap entries filtered through 90-minute Q3
time windows on NQ 1-minute data (11+ years).

Model:
  • 3 active Q3 windows: 08:15–08:38, 09:45–10:08, 11:15–11:38 (NY)
  • Kick-off: liquidity sweep, time-level rejection, or PD-array rejection
  • Entry: 50 % retracement of the IFVG zone
  • Stop: 8 BPS (0.08 %) from entry
  • TP1: 10 BPS (0.10 %) in favorable direction, 90 % exits
  • Runner: 10 % with BE stop after TP1 → holds to EOD

Usage:
    python3 q3_inverse_backtest.py
    python3 q3_inverse_backtest.py --table es_1m
"""

import argparse
import duckdb
import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import time as dt_time, timedelta, datetime
import scipy.stats as _scipy_stats

# ── PATHS ─────────────────────────────────────────────────────────────────────
DB_PATH  = Path(__file__).parent.parent / 'Fractal Sweep' / 'candle_science.duckdb'
OUT_PATH = Path(__file__).parent / 'q3_inverse_results.json'
TABLE    = 'nq_1m'

# ── ACCOUNT ───────────────────────────────────────────────────────────────────
ACCOUNT_SIZE    = 4500
RISK_PER_TRADE  = 225
POINT_VALUE     = 2.0

# ── MODEL CONSTANTS ───────────────────────────────────────────────────────────
STOP_BPS           = 8          # 0.08 % of entry → stop distance
TP1_BPS            = 10         # 0.10 % of entry → TP1 distance
INVERSION_PTS      = 2.0        # 8 ticks × 0.25 = 2.0 points
MIN_LEG_POINTS     = 10.0       # minimum directional leg size
MIN_LEG_BARS       = 5          # minimum bars in a leg
LATE_Q2_MINUTES    = 5          # parameterizable late-Q2 window
PIVOT_LEFT         = 1          # 3-bar pivot  (left=1, right=1)
PIVOT_RIGHT        = 1
OUTCOME_MAX_BARS   = 480        # 8 h of 1m bars — generous; EOD enforced
MIN_RISK_PTS       = 0.5        # sanity floor
MAX_RISK_PTS       = 200.0      # sanity ceiling

# ── 90-MINUTE CYCLE DEFINITIONS (anchor 18:00 EST) ───────────────────────────
ALL_CYCLE_DEFS = [
    dict(num=7,  q3_start=dt_time(3,45),  q3_end=dt_time(4,8),
         q2_start=dt_time(3,22),  cycle_start=dt_time(3,0),   session='London'),
    dict(num=8,  q3_start=dt_time(5,15),  q3_end=dt_time(5,38),
         q2_start=dt_time(4,52),  cycle_start=dt_time(4,30),  session='London'),
    dict(num=9,  q3_start=dt_time(6,45),  q3_end=dt_time(7,8),
         q2_start=dt_time(6,22),  cycle_start=dt_time(6,0),   session='London'),
    dict(num=10, q3_start=dt_time(8,15),  q3_end=dt_time(8,38),
         q2_start=dt_time(7,52),  cycle_start=dt_time(7,30),  session='NY'),
    dict(num=11, q3_start=dt_time(9,45),  q3_end=dt_time(10,8),
         q2_start=dt_time(9,22),  cycle_start=dt_time(9,0),   session='NY'),
    dict(num=12, q3_start=dt_time(11,15), q3_end=dt_time(11,38),
         q2_start=dt_time(10,52), cycle_start=dt_time(10,30), session='NY'),
    dict(num=13, q3_start=dt_time(12,45), q3_end=dt_time(13,8),
         q2_start=dt_time(12,22), cycle_start=dt_time(12,0),  session='NY'),
    dict(num=14, q3_start=dt_time(14,15), q3_end=dt_time(14,38),
         q2_start=dt_time(13,52), cycle_start=dt_time(13,30), session='NY'),
    dict(num=15, q3_start=dt_time(15,45), q3_end=dt_time(16,8),
         q2_start=dt_time(15,22), cycle_start=dt_time(15,0),  session='NY'),
]

# Profile 1: q3_8bps — original 3 NY cycles (10, 11, 12)
CYCLE_DEFS_8BPS = [c for c in ALL_CYCLE_DEFS if c['num'] in (10, 11, 12)]

# Profile 2: structural_lon_ny — all 9 cycles (7–15)
CYCLE_DEFS_STRUCTURAL = ALL_CYCLE_DEFS  # cycles 7–15

CYCLE_LABELS = {c['num']: f"{c['q3_start'].strftime('%H:%M')}–{c['q3_end'].strftime('%H:%M')}"
                for c in ALL_CYCLE_DEFS}

# Keep CYCLE_DEFS as default for backward compat
CYCLE_DEFS = CYCLE_DEFS_8BPS

# ── HR / DOW LABELS ──────────────────────────────────────────────────────────
HR_LABELS  = {h: f'{h:02d}:00' for h in range(24)}
DOW_NAMES  = {1: 'Mon', 2: 'Tue', 3: 'Wed', 4: 'Thu', 5: 'Fri'}
_DOW_ORDER = [1, 2, 3, 4, 5]
_DOW_LABELS = list(DOW_NAMES.values())


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════
def connect(db_path):
    return duckdb.connect(str(db_path), read_only=True)


def load_1m(con, table):
    """Load all 1m bars, convert to ET, return (full, rth)."""
    print(f"[1] Loading {table} ...")
    raw = con.execute(f"""
        SELECT
            CAST(timezone('America/New_York', timestamp) AS DATE)  AS trade_date,
            CAST(timezone('America/New_York', timestamp) AS TIME)  AS bar_time,
            open::DOUBLE AS open, high::DOUBLE AS high,
            low::DOUBLE  AS low,  close::DOUBLE AS close,
            date_part('year',   timezone('America/New_York', timestamp)) AS yr,
            date_part('month',  timezone('America/New_York', timestamp)) AS mo,
            date_part('dow',    timezone('America/New_York', timestamp)) AS dow,
            date_part('hour',   timezone('America/New_York', timestamp)) AS hr,
            date_part('minute', timezone('America/New_York', timestamp)) AS mn
        FROM {table}
        ORDER BY timestamp
    """).df()
    raw['ts'] = pd.to_datetime(
        raw['trade_date'].astype(str) + ' ' + raw['bar_time'].astype(str)
    )
    raw = raw.sort_values('ts').reset_index(drop=True).set_index('ts')
    raw_rth = raw[
        (raw['hr'] >= 7) & ((raw['hr'] < 16) | ((raw['hr'] == 16) & (raw['mn'] == 0)))
    ].copy()
    print(f"   {len(raw):,} total bars  |  {len(raw_rth):,} RTH (07:00–16:00)")
    return raw, raw_rth


def resample(df_1m, tf_min, label):
    print(f"   Building {label} bars ...")
    df2 = df_1m.copy()
    df2['ts_tf'] = df2.index.floor(f"{tf_min}min")
    agged = df2.groupby('ts_tf').agg(
        trade_date=('trade_date', 'first'), yr=('yr', 'first'),
        mo=('mo', 'first'), dow=('dow', 'first'), hr=('hr', 'first'),
        open_tf=('open', 'first'), high_tf=('high', 'max'),
        low_tf=('low', 'min'), close_tf=('close', 'last'),
    ).sort_index()
    print(f"      {len(agged):,} {label} bars")
    return agged


def df_to_arrays(df):
    """Resampled (5m/15m) OHLC → numpy arrays."""
    return dict(
        ts_ns      = df.index.view('int64').copy(),
        open       = df['open_tf'].values.astype('float64'),
        high       = df['high_tf'].values.astype('float64'),
        low        = df['low_tf'].values.astype('float64'),
        close      = df['close_tf'].values.astype('float64'),
        trade_date = df['trade_date'].values.copy(),
        yr         = df['yr'].values.astype('int32'),
        dow        = df['dow'].values.astype('int32'),
        hr         = df['hr'].values.astype('int32'),
    )


def df_1m_to_arrays(df):
    """1m OHLC → numpy arrays for vectorised resolution."""
    return dict(
        ts_ns      = df.index.view('int64').copy(),
        open       = df['open'].values.astype('float64'),
        high       = df['high'].values.astype('float64'),
        low        = df['low'].values.astype('float64'),
        close      = df['close'].values.astype('float64'),
        hr         = df['hr'].values.astype('int32'),
        mn         = df['mn'].values.astype('int32'),
        yr         = df['yr'].values.astype('int32'),
        dow        = df['dow'].values.astype('int32'),
        trade_date = df['trade_date'].values.copy(),
    )


def get_session(hr_float):
    if 8.5  <= hr_float < 11.5:  return 'NY1'
    if 11.5 <= hr_float < 16.0:  return 'NY2'
    if 7.0  <= hr_float < 8.5:   return 'PRE'
    return 'OTHER'


# ═══════════════════════════════════════════════════════════════════════════════
#  TIME LEVELS — precomputed per trading day
# ═══════════════════════════════════════════════════════════════════════════════
def precompute_time_levels(m1_arrs):
    """Return {(date, cycle_num): {mo, nyo, pmo, tmso}} for all days × cycles."""
    ts    = m1_arrs['ts_ns']
    opens = m1_arrs['open']
    hrs   = m1_arrs['hr']
    mns   = m1_arrs['mn']
    dates = m1_arrs['trade_date']
    N     = len(ts)

    cache = {}
    unique_dates = np.unique(dates)

    for d in unique_dates:
        d_mask = dates == d
        d_idx  = np.where(d_mask)[0]
        if len(d_idx) == 0:
            continue

        d_hrs = hrs[d_idx]
        d_mns = mns[d_idx]
        d_opn = opens[d_idx]

        # Midnight Open — 00:00 ET
        mo_val = None
        mo_mask = (d_hrs == 0) & (d_mns == 0)
        if mo_mask.any():
            mo_val = float(d_opn[np.argmax(mo_mask)])

        # NY Open — 07:30 ET
        nyo_val = None
        nyo_mask = (d_hrs == 7) & (d_mns == 30)
        if nyo_mask.any():
            nyo_val = float(d_opn[np.argmax(nyo_mask)])

        # PM Open — 13:30 ET
        pmo_val = None
        pmo_mask = (d_hrs == 13) & (d_mns == 30)
        if pmo_mask.any():
            pmo_val = float(d_opn[np.argmax(pmo_mask)])

        for cyc in ALL_CYCLE_DEFS:
            # TMSO = Q2 opening price (first bar at or after Q2 start)
            q2h = cyc['q2_start'].hour
            q2m = cyc['q2_start'].minute
            tmso_val = None
            # Q2 start might be :22 or :52 — find nearest 1m bar
            for dm in (q2m, q2m + 1):
                tmask = (d_hrs == q2h) & (d_mns == dm)
                if tmask.any():
                    tmso_val = float(d_opn[np.argmax(tmask)])
                    break

            cache[(str(d)[:10], cyc['num'])] = dict(
                mo=mo_val, nyo=nyo_val, pmo=pmo_val, tmso=tmso_val)

    return cache


def precompute_hourly_ranges(m1_arrs):
    """Return {(date_str, hr): range_pts} for MAE/MFE normalization."""
    dates = m1_arrs['trade_date']
    hrs   = m1_arrs['hr']
    highs = m1_arrs['high']
    lows  = m1_arrs['low']

    hr_range = {}
    unique_dates = np.unique(dates)
    for d in unique_dates:
        d_mask = dates == d
        d_idx  = np.where(d_mask)[0]
        for h in np.unique(hrs[d_idx]):
            hm = d_idx[(hrs[d_idx] == h)]
            if len(hm) == 0:
                continue
            r = float(highs[hm].max() - lows[hm].min())
            hr_range[(str(d)[:10], int(h))] = max(r, 0.25)
    return hr_range


# ═══════════════════════════════════════════════════════════════════════════════
#  FVG DETECTION
# ═══════════════════════════════════════════════════════════════════════════════
def detect_fvgs(highs, lows, start_idx, end_idx):
    """
    Detect 3-candle Fair Value Gaps in the given bar range.
    Bullish FVG (BISI): candle[i-2].high < candle[i].low  (gap up)
    Bearish FVG (SIBI): candle[i-2].low  > candle[i].high (gap down)

    Returns list of dicts: {type, top, bottom, mid, bar_idx (of candle 3)}
    """
    fvgs = []
    if end_idx - start_idx < 3:
        return fvgs

    h = highs[start_idx:end_idx]
    l = lows[start_idx:end_idx]
    n = len(h)

    for i in range(2, n):
        # Bullish FVG: gap between candle[i-2] high and candle[i] low
        if h[i - 2] < l[i]:
            top = float(l[i])
            bot = float(h[i - 2])
            fvgs.append(dict(type='BISI', top=top, bottom=bot,
                             mid=(top + bot) / 2.0,
                             bar_idx=start_idx + i))
        # Bearish FVG: gap between candle[i-2] low and candle[i] high
        if l[i - 2] > h[i]:
            top = float(l[i - 2])
            bot = float(h[i])
            fvgs.append(dict(type='SIBI', top=top, bottom=bot,
                             mid=(top + bot) / 2.0,
                             bar_idx=start_idx + i))
    return fvgs


def detect_fvgs_htf(arrs, start_ts_ns, end_ts_ns):
    """Detect FVGs on higher-TF (5m/15m) arrays within a timestamp range."""
    ts = arrs['ts_ns']
    si = int(np.searchsorted(ts, start_ts_ns, side='left'))
    ei = int(np.searchsorted(ts, end_ts_ns, side='right'))
    if ei - si < 3:
        return []
    h = arrs['high']
    l = arrs['low']
    fvgs = []
    for i in range(si + 2, ei):
        if h[i - 2] < l[i]:
            fvgs.append(dict(type='BISI', top=float(l[i]), bottom=float(h[i - 2]),
                             bar_idx=i))
        if l[i - 2] > h[i]:
            fvgs.append(dict(type='SIBI', top=float(l[i - 2]), bottom=float(h[i]),
                             bar_idx=i))
    return fvgs


# ═══════════════════════════════════════════════════════════════════════════════
#  INVERSION DETECTION
# ═══════════════════════════════════════════════════════════════════════════════
def detect_inversions(closes, fvgs, start_idx, end_idx):
    """
    Check each FVG for inversion within [start_idx, end_idx).
    Bullish FVG inversed (→ bearish IFVG): close < fvg.bottom - INVERSION_PTS
    Bearish FVG inversed (→ bullish IFVG): close > fvg.top + INVERSION_PTS

    Returns list of IFVG dicts:
      {direction, top, bottom, mid, entry_50, inv_bar_idx, fvg}
    direction = trade direction the IFVG supports (LONG or SHORT)
    """
    ifvgs = []
    c = closes[start_idx:end_idx]
    n = len(c)

    for fvg in fvgs:
        # FVG must have formed before the scan window ends
        if fvg['bar_idx'] >= end_idx:
            continue

        # Scan from bar after FVG formation to end of window
        scan_start = max(fvg['bar_idx'] + 1, start_idx) - start_idx
        if scan_start >= n:
            continue

        if fvg['type'] == 'BISI':
            # Bullish FVG inversed → now bearish → SHORT setup
            for j in range(scan_start, n):
                if c[j] < fvg['bottom'] - INVERSION_PTS:
                    inv_idx = start_idx + j
                    ifvgs.append(dict(
                        direction='SHORT',
                        top=fvg['top'], bottom=fvg['bottom'],
                        mid=fvg['mid'],
                        entry_50=(fvg['top'] + fvg['bottom']) / 2.0,
                        inv_bar_idx=inv_idx,
                        fvg=fvg,
                    ))
                    break

        elif fvg['type'] == 'SIBI':
            # Bearish FVG inversed → now bullish → LONG setup
            for j in range(scan_start, n):
                if c[j] > fvg['top'] + INVERSION_PTS:
                    inv_idx = start_idx + j
                    ifvgs.append(dict(
                        direction='LONG',
                        top=fvg['top'], bottom=fvg['bottom'],
                        mid=fvg['mid'],
                        entry_50=(fvg['top'] + fvg['bottom']) / 2.0,
                        inv_bar_idx=inv_idx,
                        fvg=fvg,
                    ))
                    break

    return ifvgs


# ═══════════════════════════════════════════════════════════════════════════════
#  DIRECTIONAL LEG IDENTIFICATION
# ═══════════════════════════════════════════════════════════════════════════════
def find_pivots(highs, lows, start_idx, end_idx, left=PIVOT_LEFT, right=PIVOT_RIGHT):
    """
    Find 3-bar swing pivots in [start_idx, end_idx).
    Returns (pivot_highs, pivot_lows): lists of (bar_idx, price).
    """
    ph, pl = [], []
    h = highs
    l = lows
    for i in range(start_idx + left, end_idx - right):
        # Pivot high
        is_ph = True
        for k in range(1, left + 1):
            if h[i - k] >= h[i]:
                is_ph = False
                break
        if is_ph:
            for k in range(1, right + 1):
                if h[i + k] >= h[i]:
                    is_ph = False
                    break
        if is_ph:
            ph.append((i, float(h[i])))

        # Pivot low
        is_pl = True
        for k in range(1, left + 1):
            if l[i - k] <= l[i]:
                is_pl = False
                break
        if is_pl:
            for k in range(1, right + 1):
                if l[i + k] <= l[i]:
                    is_pl = False
                    break
        if is_pl:
            pl.append((i, float(l[i])))

    return ph, pl


def identify_leg(highs, lows, end_idx, lookback=40):
    """
    Find the most recent clear directional leg ending at or before end_idx.
    Returns (leg_high, leg_low, leg_dir, midpoint, is_choppy).
    leg_dir = 'UP' (low→high) or 'DOWN' (high→low).
    """
    start = max(0, end_idx - lookback)
    if end_idx - start < MIN_LEG_BARS:
        return None, None, None, None, True

    seg_h = highs[start:end_idx]
    seg_l = lows[start:end_idx]

    hi_val = float(seg_h.max())
    lo_val = float(seg_l.min())
    rng = hi_val - lo_val

    if rng < MIN_LEG_POINTS:
        return None, None, None, None, True

    hi_idx = int(np.argmax(seg_h))
    lo_idx = int(np.argmin(seg_l))

    # Determine leg direction by which extreme came first
    if lo_idx < hi_idx:
        leg_dir = 'UP'
    elif hi_idx < lo_idx:
        leg_dir = 'DOWN'
    else:
        return None, None, None, None, True

    # Check bar span
    span = abs(hi_idx - lo_idx)
    if span < MIN_LEG_BARS:
        return None, None, None, None, True

    midpoint = (hi_val + lo_val) / 2.0
    return hi_val, lo_val, leg_dir, midpoint, False


# ═══════════════════════════════════════════════════════════════════════════════
#  KICK-OFF CONDITIONS
# ═══════════════════════════════════════════════════════════════════════════════
def detect_kickoff(m1_arrs, arrs_5m, arrs_15m,
                   scan_start, scan_end, time_levels, day_fvgs_5m, day_fvgs_15m,
                   day_pivots_high, day_pivots_low):
    """
    Check for at least one kick-off condition in [scan_start, scan_end):
      (a) Liquidity sweep — price takes out a prior pivot high or low
      (b) Time level rejection — wick through MO/NYO/PMO/TMSO, close back
      (c) PD array rejection — wick through 5m/15m FVG, close back

    Returns (kicked_off, kickoff_type, kickoff_bar_idx) or (False, None, None).
    """
    h = m1_arrs['high']
    l = m1_arrs['low']
    c = m1_arrs['close']
    o = m1_arrs['open']

    # (a) Liquidity sweep — prior pivot taken out
    for i in range(scan_start, scan_end):
        # Check pivot highs swept (price goes above)
        for (pidx, plevel) in day_pivots_high:
            if pidx >= i:
                continue
            if h[i] > plevel and c[i] <= plevel:
                return True, 'liquidity_sweep', i
        # Check pivot lows swept (price goes below)
        for (pidx, plevel) in day_pivots_low:
            if pidx >= i:
                continue
            if l[i] < plevel and c[i] >= plevel:
                return True, 'liquidity_sweep', i

    # (b) Time level rejection — wick through, close back
    levels = []
    for k in ('mo', 'nyo', 'pmo', 'tmso'):
        v = time_levels.get(k)
        if v is not None:
            levels.append(v)

    for i in range(scan_start, scan_end):
        for lev in levels:
            # Wick above level, close below → bearish rejection
            if h[i] > lev and c[i] <= lev and o[i] <= lev:
                return True, 'time_level_rejection', i
            # Wick below level, close above → bullish rejection
            if l[i] < lev and c[i] >= lev and o[i] >= lev:
                return True, 'time_level_rejection', i

    # (c) PD array rejection — wick through 5m/15m FVG, close back
    all_htf_fvgs = day_fvgs_5m + day_fvgs_15m
    for i in range(scan_start, scan_end):
        for fvg in all_htf_fvgs:
            # Bearish FVG rejection (wick into SIBI, close back below)
            if fvg['type'] == 'SIBI':
                if h[i] >= fvg['bottom'] and c[i] < fvg['bottom']:
                    return True, 'pd_array_rejection', i
            # Bullish FVG rejection (wick into BISI, close back above)
            if fvg['type'] == 'BISI':
                if l[i] <= fvg['top'] and c[i] > fvg['top']:
                    return True, 'pd_array_rejection', i

    return False, None, None


# ═══════════════════════════════════════════════════════════════════════════════
#  50 % RETRACEMENT ENTRY CHECK
# ═══════════════════════════════════════════════════════════════════════════════
def find_50pct_retracement(m1_arrs, ifvg, search_start, search_end):
    """
    After inversion, check if price retraces to the 50 % level of the IFVG.
    For LONG (bullish IFVG): price must dip to or below entry_50 → entry at entry_50
    For SHORT (bearish IFVG): price must rise to or above entry_50 → entry at entry_50

    Returns (entry_bar_idx, entry_price) or (None, None).
    """
    h = m1_arrs['high']
    l = m1_arrs['low']
    entry_50 = ifvg['entry_50']

    for i in range(search_start, search_end):
        if ifvg['direction'] == 'LONG':
            if l[i] <= entry_50:
                return i, entry_50
        else:  # SHORT
            if h[i] >= entry_50:
                return i, entry_50
    return None, None


def find_boundary_retest(m1_arrs, ifvg, search_start, search_end):
    """
    After inversion, check if price retests the IFVG boundary (edge of zone).
    For LONG (bearish FVG inversed → bullish IFVG):
      price must dip to or below ifvg['top'] → entry at ifvg['top']
    For SHORT (bullish FVG inversed → bearish IFVG):
      price must rise to or above ifvg['bottom'] → entry at ifvg['bottom']

    Returns (entry_bar_idx, entry_price) or (None, None).
    """
    h = m1_arrs['high']
    l = m1_arrs['low']

    if ifvg['direction'] == 'LONG':
        entry_level = ifvg['top']
        for i in range(search_start, search_end):
            if l[i] <= entry_level:
                return i, entry_level
    else:  # SHORT
        entry_level = ifvg['bottom']
        for i in range(search_start, search_end):
            if h[i] >= entry_level:
                return i, entry_level

    return None, None


# ═══════════════════════════════════════════════════════════════════════════════
#  SETUP DETECTION ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════
def detect_q3_setups(m1_arrs, arrs_5m, arrs_15m,
                     time_levels_cache, hr_range_cache,
                     cycle_defs=None, entry_mode='50pct'):
    """
    Main detection loop. For each trading day × each Q3 window:
    1. Compute late-Q2 + Q3 bar range
    2. Identify directional leg
    3. Detect kick-off
    4. Detect FVGs + inversions
    5. Premium/discount filter
    6. 50 % retracement entry
    7. Build base_row

    Returns (all_rows, pending) — all_rows includes rejected; pending = valid entries.
    """
    if cycle_defs is None:
        cycle_defs = CYCLE_DEFS

    ts_ns  = m1_arrs['ts_ns']
    highs  = m1_arrs['high']
    lows   = m1_arrs['low']
    closes = m1_arrs['close']
    opens  = m1_arrs['open']
    hrs    = m1_arrs['hr']
    mns    = m1_arrs['mn']
    yrs    = m1_arrs['yr']
    dows   = m1_arrs['dow']
    dates  = m1_arrs['trade_date']
    N      = len(ts_ns)

    all_rows = []
    pending  = []
    active_trade_end_idx = -1  # track active trade for "don't exit" rule

    unique_dates = sorted(set(str(d)[:10] for d in np.unique(dates)))
    print(f"[2] Scanning {len(unique_dates)} trading days × {len(cycle_defs)} cycles ...")

    setup_count = 0
    for date_str in unique_dates:
        # Find bar range for this calendar date
        d_mask  = np.array([str(d)[:10] == date_str for d in dates])
        d_idx   = np.where(d_mask)[0]
        if len(d_idx) == 0:
            continue

        day_start = int(d_idx[0])
        day_end   = int(d_idx[-1]) + 1

        # Precompute FVGs for this day (1m) — used for inversion detection
        day_fvgs_1m = detect_fvgs(highs, lows, day_start, day_end)

        # Precompute 5m/15m FVGs for this day (for kick-off PD array rejection)
        day_ts_start = ts_ns[day_start]
        day_ts_end   = ts_ns[min(day_end - 1, N - 1)]
        day_fvgs_5m  = detect_fvgs_htf(arrs_5m, day_ts_start, day_ts_end)
        day_fvgs_15m = detect_fvgs_htf(arrs_15m, day_ts_start, day_ts_end)

        # Precompute pivots for this day (for kick-off liquidity sweep)
        day_ph, day_pl = find_pivots(highs, lows, day_start, day_end)

        for cyc in cycle_defs:
            cycle_num = cyc['num']
            tl_key = (date_str, cycle_num)
            time_levels = time_levels_cache.get(tl_key, {})

            # Compute bar indices for late-Q2 and Q3
            q3_sh = cyc['q3_start'].hour
            q3_sm = cyc['q3_start'].minute
            q3_eh = cyc['q3_end'].hour
            q3_em = cyc['q3_end'].minute

            # Late Q2 = Q3_start - LATE_Q2_MINUTES
            late_q2_m = q3_sm - LATE_Q2_MINUTES
            late_q2_h = q3_sh
            if late_q2_m < 0:
                late_q2_m += 60
                late_q2_h -= 1

            # Find bar indices
            q3_scan_start = None
            q3_scan_end   = None
            late_q2_start = None

            for i in range(day_start, day_end):
                ih = int(hrs[i])
                im = int(mns[i])
                if late_q2_start is None and ih == late_q2_h and im >= late_q2_m:
                    late_q2_start = i
                if q3_scan_start is None and (ih > q3_sh or (ih == q3_sh and im >= q3_sm)):
                    q3_scan_start = i
                if ih > q3_eh or (ih == q3_eh and im > q3_em):
                    q3_scan_end = i
                    break

            if late_q2_start is None:
                late_q2_start = q3_scan_start
            if q3_scan_start is None:
                continue
            if q3_scan_end is None:
                q3_scan_end = day_end

            # Use late_q2_start as the overall scan start for kick-off + inversion
            scan_start = late_q2_start
            scan_end   = q3_scan_end

            if scan_end <= scan_start:
                continue

            # ── Step 2: Identify directional leg ──────────────────────────────
            leg_hi, leg_lo, leg_dir, midpoint, is_choppy = identify_leg(
                highs, lows, scan_start, lookback=60)

            base_row_template = dict(
                date=date_str, yr=int(yrs[scan_start]) if scan_start < N else 0,
                dow=int(dows[scan_start]) if scan_start < N else 0,
                cycle_num=cycle_num, cycle_label=CYCLE_LABELS[cycle_num],
            )

            if is_choppy:
                all_rows.append({**base_row_template, 'rejected_by': 'TIME_DISTORTION',
                                 'outcome': 'INVALID', 'r': 0, 'direction': ''})
                continue

            # ── Step 3: Kick-off condition ────────────────────────────────────
            kicked, kickoff_type, kickoff_idx = detect_kickoff(
                m1_arrs, arrs_5m, arrs_15m,
                scan_start, scan_end, time_levels,
                day_fvgs_5m, day_fvgs_15m, day_ph, day_pl)

            if not kicked:
                all_rows.append({**base_row_template, 'rejected_by': 'NO_KICKOFF',
                                 'outcome': 'INVALID', 'r': 0, 'direction': ''})
                continue

            # ── Step 4: Detect FVG inversions in scan window ──────────────────
            # Filter to FVGs formed on this day before scan_end
            eligible_fvgs = [f for f in day_fvgs_1m if f['bar_idx'] < scan_end]
            ifvgs = detect_inversions(closes, eligible_fvgs, scan_start, scan_end)

            if not ifvgs:
                all_rows.append({**base_row_template, 'rejected_by': 'NO_IFVG',
                                 'outcome': 'INVALID', 'r': 0, 'direction': ''})
                continue

            # ── Step 5: Premium/discount filter + select best IFVG ────────────
            valid_ifvgs = []
            for ifvg in ifvgs:
                if ifvg['direction'] == 'SHORT' and ifvg['mid'] > midpoint:
                    valid_ifvgs.append(ifvg)  # SHORT in premium
                elif ifvg['direction'] == 'LONG' and ifvg['mid'] < midpoint:
                    valid_ifvgs.append(ifvg)  # LONG in discount

            if not valid_ifvgs:
                all_rows.append({**base_row_template, 'rejected_by': 'WRONG_ZONE',
                                 'outcome': 'INVALID', 'r': 0, 'direction': ''})
                continue

            # Select most premium (SHORT) or most discount (LONG)
            if valid_ifvgs[0]['direction'] == 'SHORT':
                best_ifvg = max(valid_ifvgs, key=lambda x: x['mid'])
            else:
                best_ifvg = min(valid_ifvgs, key=lambda x: x['mid'])

            # ── Step 6: Entry (retracement or boundary retest) ────────────────
            retest_start = best_ifvg['inv_bar_idx'] + 1
            retest_end   = min(scan_end + 30, day_end)  # small grace past Q3

            if entry_mode == 'boundary':
                entry_idx, entry_price = find_boundary_retest(
                    m1_arrs, best_ifvg, retest_start, retest_end)
            else:
                entry_idx, entry_price = find_50pct_retracement(
                    m1_arrs, best_ifvg, retest_start, retest_end)

            if entry_idx is None:
                all_rows.append({**base_row_template, 'rejected_by': 'NO_RETRACEMENT',
                                 'outcome': 'INVALID', 'r': 0,
                                 'direction': best_ifvg['direction']})
                continue

            # ── Step 7: Check active trade rule ───────────────────────────────
            if entry_idx <= active_trade_end_idx:
                all_rows.append({**base_row_template, 'rejected_by': 'ACTIVE_TRADE',
                                 'outcome': 'INVALID', 'r': 0,
                                 'direction': best_ifvg['direction']})
                continue

            # ── Step 8: Build entry ───────────────────────────────────────────
            direction  = best_ifvg['direction']
            stop_dist  = entry_price * STOP_BPS / 10000.0
            tp1_dist   = entry_price * TP1_BPS / 10000.0

            if direction == 'LONG':
                stop_price   = entry_price - stop_dist
                target_price = entry_price + tp1_dist
            else:
                stop_price   = entry_price + stop_dist
                target_price = entry_price - tp1_dist

            # Find the nearest swing high/low to the FVG that created the inversion
            # SHORT (bullish FVG inversed) → stop at nearest swing high before FVG
            # LONG (bearish FVG inversed) → stop at nearest swing low before FVG
            fvg_bar = best_ifvg['fvg']['bar_idx']
            fvg_swing_high = None
            fvg_swing_low  = None
            # Search day pivots for nearest to FVG bar
            if direction == 'SHORT':
                # Find nearest pivot high at or before the FVG bar
                best_ph = None
                for (pidx, plevel) in day_ph:
                    if pidx <= fvg_bar:
                        if best_ph is None or abs(pidx - fvg_bar) < abs(best_ph[0] - fvg_bar):
                            best_ph = (pidx, plevel)
                if best_ph is not None:
                    fvg_swing_high = best_ph[1]
                else:
                    # Fallback: highest high in 10 bars before FVG
                    lookback_s = max(day_start, fvg_bar - 10)
                    fvg_swing_high = float(highs[lookback_s:fvg_bar + 1].max())
            else:  # LONG
                best_pl = None
                for (pidx, plevel) in day_pl:
                    if pidx <= fvg_bar:
                        if best_pl is None or abs(pidx - fvg_bar) < abs(best_pl[0] - fvg_bar):
                            best_pl = (pidx, plevel)
                if best_pl is not None:
                    fvg_swing_low = best_pl[1]
                else:
                    lookback_s = max(day_start, fvg_bar - 10)
                    fvg_swing_low = float(lows[lookback_s:fvg_bar + 1].min())

            risk_pts = abs(entry_price - stop_price)
            entry_hr = int(hrs[entry_idx])
            entry_mn = int(mns[entry_idx])
            session  = get_session(entry_hr + entry_mn / 60.0)
            hr_key   = (date_str, entry_hr)
            hour_range_pts = hr_range_cache.get(hr_key, risk_pts * 5)

            row = dict(
                date=date_str,
                yr=int(yrs[entry_idx]),
                dow=int(dows[entry_idx]),
                direction=direction,
                hr=entry_hr,
                mn=entry_mn,
                session=session,
                cycle_num=cycle_num,
                cycle_label=CYCLE_LABELS[cycle_num],
                kickoff_type=kickoff_type,
                entry_price=round(entry_price, 2),
                stop_price=round(stop_price, 2),
                target_price=round(target_price, 2),
                risk_pts=round(risk_pts, 2),
                base_risk=round(risk_pts, 2),
                ifvg_top=round(best_ifvg['top'], 2),
                ifvg_bottom=round(best_ifvg['bottom'], 2),
                leg_high=round(leg_hi, 2) if leg_hi else None,
                leg_low=round(leg_lo, 2) if leg_lo else None,
                leg_midpoint=round(midpoint, 2) if midpoint else None,
                fvg_swing_high=round(fvg_swing_high, 2) if fvg_swing_high else None,
                fvg_swing_low=round(fvg_swing_low, 2) if fvg_swing_low else None,
                tmso_price=time_levels.get('tmso'),
                hour_range_pts=round(hour_range_pts, 2),
                rejected_by='',
                outcome='',
                r=0.0,
                mae_pct=0.0,
                mfe_pct=0.0,
                mae_pct_hr=0.0,
                mfe_pct_hr=0.0,
                tp1_hit=False,
                runner_exit_r=0.0,
            )
            all_rows.append(row)

            pend = dict(
                row_idx=len(all_rows) - 1,
                entry_ts_ns=int(ts_ns[entry_idx]),
                entry_price=entry_price,
                stop_price=stop_price,
                target_price=target_price,
                direction=direction,
                hour_range_pts=hour_range_pts,
                # EOD: find 16:00 bar index for this day
                eod_idx=None,
                tmso_price=time_levels.get('tmso'),
            )
            # Find EOD bar (16:00)
            for j in range(entry_idx, day_end):
                if hrs[j] >= 16:
                    pend['eod_idx'] = j
                    break
            if pend['eod_idx'] is None:
                pend['eod_idx'] = day_end - 1

            pending.append(pend)
            setup_count += 1

    print(f"   {setup_count} valid setups detected  |  {len(all_rows)} total rows (incl. rejected)")
    return all_rows, pending


# ═══════════════════════════════════════════════════════════════════════════════
#  OUTCOME RESOLUTION — Q3 Inverse (90/10 structural)
# ═══════════════════════════════════════════════════════════════════════════════
def resolve_outcomes_q3(m1_arrs, pending):
    """
    Phase 1: bar-by-bar scan for SL (8 BPS) or TP1 (10 BPS).
      SL first  → LOSS, r = -1.0
      TP1 first → 90% exits at +1.25R. Runner phase.
      EOD       → mark to market
    Phase 2 (runner, 10%): BE stop after TP1 → holds to EOD.
      net_r = 0.90 × 1.25 + 0.10 × runner_exit_r

    Returns list of (outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r).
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
        target_price = e['target_price']
        direction    = e['direction']
        eod_idx      = e['eod_idx']

        risk = abs(entry_price - stop_price)
        if risk < MIN_RISK_PTS or risk > MAX_RISK_PTS:
            results.append(('INVALID', 0.0, 0.0, 0.0, False, 0.0))
            continue

        start = int(np.searchsorted(ts_ns, e['entry_ts_ns'], side='right'))
        end   = min(start + OUTCOME_MAX_BARS, N)
        # Enforce EOD
        if eod_idx is not None and eod_idx < end:
            end = eod_idx + 1

        if start >= N or start >= end:
            results.append(('EXPIRED', 0.0, 0.0, 0.0, False, 0.0))
            continue

        h = highs[start:end]
        l = lows[start:end]

        # ── Vectorised TP1 / SL detection ────────────────────────────────────
        if direction == 'LONG':
            tp1_hit_arr = h >= target_price
            sl_hit_arr  = l <= stop_price
        else:
            tp1_hit_arr = l <= target_price
            sl_hit_arr  = h >= stop_price

        tp1_any = tp1_hit_arr.any()
        sl_any  = sl_hit_arr.any()
        tp1_idx = int(np.argmax(tp1_hit_arr)) if tp1_any else len(h)
        sl_idx  = int(np.argmax(sl_hit_arr))  if sl_any  else len(h)

        # ── MAE / MFE over full trade window ─────────────────────────────────
        if direction == 'LONG':
            mae_pct = round(float(max(0.0, entry_price - l.min()) / entry_price * 100), 4)
            mfe_pct = round(float(max(0.0, h.max() - entry_price) / entry_price * 100), 4)
        else:
            mae_pct = round(float(max(0.0, h.max() - entry_price) / entry_price * 100), 4)
            mfe_pct = round(float(max(0.0, entry_price - l.min()) / entry_price * 100), 4)

        # ── Outcome determination ─────────────────────────────────────���──────
        if not tp1_any and not sl_any:
            # Expired / EOD mark-to-market
            last_r = ((closes[start + len(h) - 1] - entry_price) / risk
                      if direction == 'LONG'
                      else (entry_price - closes[start + len(h) - 1]) / risk)
            results.append(('EXPIRED', round(float(last_r), 3), mae_pct, mfe_pct, False, 0.0))
            continue

        if sl_any and (not tp1_any or sl_idx < tp1_idx):
            results.append(('LOSS', -1.0, mae_pct, mfe_pct, False, 0.0))
            continue

        # ── TP1 hit first — run the runner with BE stop ───────��──────────────
        runner_start = tp1_idx + 1
        runner_end   = len(h)
        runner_exit_r = 0.0

        if runner_start < runner_end:
            rh = h[runner_start:runner_end]
            rl = l[runner_start:runner_end]
            if direction == 'LONG':
                be_hit = rl <= entry_price
            else:
                be_hit = rh >= entry_price

            if not be_hit.any():
                # Runner survived to EOD — mark to market
                last_close = closes[start + runner_end - 1]
                if direction == 'LONG':
                    runner_exit_r = (last_close - entry_price) / risk
                else:
                    runner_exit_r = (entry_price - last_close) / risk
                runner_exit_r = max(0.0, round(float(runner_exit_r), 3))
            # else: runner hit BE → runner_exit_r = 0.0

        net_r = round(0.90 * 1.25 + 0.10 * runner_exit_r, 3)
        results.append(('WIN', net_r, mae_pct, mfe_pct, True, runner_exit_r))

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  TARGET HIERARCHY — for structural profile
# ═══════════════════════════════════════════════════════════════════════════════
def compute_target_hierarchy(m1_arrs, entry_idx, direction, entry_price,
                             time_levels, day_fvgs_5m, day_fvgs_15m,
                             day_start, day_end):
    """
    Build ordered list of target levels in the hierarchy:
      1. Candle body liquidity (open/close of prior candles)
      2. TMSO
      3. Internal liquidity (unswept 3-bar pivots)
      4. External liquidity (session range high/low)
      5. Time levels (MO, NYO, PMO)
      6. PD arrays (5m/15m FVGs in path)

    Returns list of (price, label) sorted by distance from entry in favorable direction.
    """
    opens  = m1_arrs['open']
    closes = m1_arrs['close']
    highs  = m1_arrs['high']
    lows   = m1_arrs['low']

    targets = []

    # 1. Candle body liquidity — open/close of candles in the lookback window
    lookback_start = max(day_start, entry_idx - 60)
    for i in range(lookback_start, entry_idx):
        for price in (float(opens[i]), float(closes[i])):
            if direction == 'LONG' and price > entry_price:
                targets.append((price, 'candle_body'))
            elif direction == 'SHORT' and price < entry_price:
                targets.append((price, 'candle_body'))

    # 2. TMSO
    tmso = time_levels.get('tmso')
    if tmso is not None:
        if direction == 'LONG' and tmso > entry_price:
            targets.append((tmso, 'tmso'))
        elif direction == 'SHORT' and tmso < entry_price:
            targets.append((tmso, 'tmso'))

    # 3. Internal liquidity — unswept pivots
    ph, pl = find_pivots(highs, lows, day_start, entry_idx)
    for (_, plevel) in ph:
        if direction == 'LONG' and plevel > entry_price:
            targets.append((plevel, 'internal_liq'))
    for (_, plevel) in pl:
        if direction == 'SHORT' and plevel < entry_price:
            targets.append((plevel, 'internal_liq'))

    # 4. External liquidity — session range high/low up to entry
    if entry_idx > day_start:
        session_high = float(highs[day_start:entry_idx].max())
        session_low  = float(lows[day_start:entry_idx].min())
        if direction == 'LONG' and session_high > entry_price:
            targets.append((session_high, 'external_liq'))
        if direction == 'SHORT' and session_low < entry_price:
            targets.append((session_low, 'external_liq'))

    # 5. Time levels — MO, NYO, PMO
    for key, label in [('mo', 'midnight_open'), ('nyo', 'ny_open'), ('pmo', 'pm_open')]:
        lev = time_levels.get(key)
        if lev is not None:
            if direction == 'LONG' and lev > entry_price:
                targets.append((lev, label))
            elif direction == 'SHORT' and lev < entry_price:
                targets.append((lev, label))

    # 6. PD arrays — 5m/15m FVGs in the path
    for fvg in (day_fvgs_5m + day_fvgs_15m):
        mid = (fvg.get('top', 0) + fvg.get('bottom', 0)) / 2.0
        if direction == 'LONG' and mid > entry_price:
            targets.append((mid, 'pd_array'))
        elif direction == 'SHORT' and mid < entry_price:
            targets.append((mid, 'pd_array'))

    # Sort by distance from entry (nearest first)
    targets.sort(key=lambda t: abs(t[0] - entry_price))

    # Deduplicate levels that are very close (within 0.5 pts)
    deduped = []
    for t in targets:
        if not deduped or abs(t[0] - deduped[-1][0]) > 0.5:
            deduped.append(t)

    return deduped


# ═══════════════════════════════════════════════════════════════════════════════
#  OUTCOME RESOLUTION — Structural Based Stop, 60/40 runner-to-next-Q3
# ═══════════════════════════════════════════════════════════════════════════════
def resolve_outcomes_structural(m1_arrs, pending, next_q3_indices):
    """
    Structural profile:
      - Stop: swing high (SHORT) or swing low (LONG) of directional leg
      - TP1: first target in hierarchy
      - 60% exits at TP1
      - 40% runner with BE stop → exits at next Q3 setup or EOD
      - net_r = 0.60 × tp1_r + 0.40 × runner_exit_r

    next_q3_indices: list of bar indices where subsequent Q3 setups fire,
                     used to close the runner.

    Returns list of (outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r).
    """
    ts_ns  = m1_arrs['ts_ns']
    highs  = m1_arrs['high']
    lows   = m1_arrs['low']
    closes = m1_arrs['close']
    hrs    = m1_arrs['hr']
    N      = len(ts_ns)

    # Build sorted array of next-Q3 bar indices for fast lookup
    q3_arr = np.array(sorted(next_q3_indices)) if next_q3_indices else np.array([], dtype=int)

    results = []
    for e in pending:
        entry_price  = e['entry_price']
        stop_price   = e['stop_price']
        target_price = e['target_price']  # TP1 from hierarchy
        direction    = e['direction']
        eod_idx      = e['eod_idx']

        risk = abs(entry_price - stop_price)
        if risk < MIN_RISK_PTS or risk > MAX_RISK_PTS:
            results.append(('INVALID', 0.0, 0.0, 0.0, False, 0.0))
            continue

        start = int(np.searchsorted(ts_ns, e['entry_ts_ns'], side='right'))
        end   = min(start + OUTCOME_MAX_BARS, N)
        # Enforce EOD (16:08 for last cycle)
        if eod_idx is not None and eod_idx < end:
            end = eod_idx + 1

        if start >= N or start >= end:
            results.append(('EXPIRED', 0.0, 0.0, 0.0, False, 0.0))
            continue

        h = highs[start:end]
        l = lows[start:end]

        # ── TP1 / SL detection ───────────────────────────────────────────
        if direction == 'LONG':
            tp1_hit_arr = h >= target_price
            sl_hit_arr  = l <= stop_price
        else:
            tp1_hit_arr = l <= target_price
            sl_hit_arr  = h >= stop_price

        tp1_any = tp1_hit_arr.any()
        sl_any  = sl_hit_arr.any()
        tp1_idx = int(np.argmax(tp1_hit_arr)) if tp1_any else len(h)
        sl_idx  = int(np.argmax(sl_hit_arr))  if sl_any  else len(h)

        # ── MAE / MFE ────────────────────────────────────────────────────
        if direction == 'LONG':
            mae_pct = round(float(max(0.0, entry_price - l.min()) / entry_price * 100), 4)
            mfe_pct = round(float(max(0.0, h.max() - entry_price) / entry_price * 100), 4)
        else:
            mae_pct = round(float(max(0.0, h.max() - entry_price) / entry_price * 100), 4)
            mfe_pct = round(float(max(0.0, entry_price - l.min()) / entry_price * 100), 4)

        # ── Outcome ──────────────────────────────────────────────────────
        if not tp1_any and not sl_any:
            last_r = ((closes[start + len(h) - 1] - entry_price) / risk
                      if direction == 'LONG'
                      else (entry_price - closes[start + len(h) - 1]) / risk)
            results.append(('EXPIRED', round(float(last_r), 3), mae_pct, mfe_pct, False, 0.0))
            continue

        if sl_any and (not tp1_any or sl_idx < tp1_idx):
            results.append(('LOSS', -1.0, mae_pct, mfe_pct, False, 0.0))
            continue

        # ── TP1 hit — 60% exits, 40% runner ─────────────────────────────
        tp1_r = abs(target_price - entry_price) / risk
        tp1_abs_idx = start + tp1_idx  # absolute bar index

        # Find runner exit: next Q3 setup OR EOD, whichever first
        runner_end_idx = eod_idx if eod_idx is not None else (start + len(h) - 1)

        # Check if there's a next Q3 setup after TP1
        if len(q3_arr) > 0:
            pos = np.searchsorted(q3_arr, tp1_abs_idx, side='right')
            if pos < len(q3_arr):
                next_q3 = int(q3_arr[pos])
                if next_q3 < runner_end_idx:
                    runner_end_idx = next_q3

        runner_exit_r = 0.0
        if tp1_abs_idx < runner_end_idx and runner_end_idx < N:
            # Runner scans from TP1+1 to runner_end with BE stop
            r_start = tp1_abs_idx + 1
            r_end   = runner_end_idx + 1
            if r_start < r_end and r_end <= N:
                rh = highs[r_start:r_end]
                rl = lows[r_start:r_end]
                if direction == 'LONG':
                    be_hit = rl <= entry_price
                else:
                    be_hit = rh >= entry_price

                if be_hit.any():
                    # BE hit — runner exits at 0
                    runner_exit_r = 0.0
                else:
                    # Runner survived to next Q3 / EOD — mark to market
                    last_close = closes[min(r_end - 1, N - 1)]
                    if direction == 'LONG':
                        runner_exit_r = (last_close - entry_price) / risk
                    else:
                        runner_exit_r = (entry_price - last_close) / risk
                    runner_exit_r = max(0.0, round(float(runner_exit_r), 3))

        net_r = round(0.60 * tp1_r + 0.40 * runner_exit_r, 3)
        results.append(('WIN', net_r, mae_pct, mfe_pct, True, runner_exit_r))

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  STATISTICS HELPERS  (reused from Fractal Sweep patterns)
# ═══════════════════════════════════════════════════════════════════════════════
def agg(g):
    """Aggregate a group of trades into summary stats."""
    n = len(g)
    if n == 0:
        return dict(n=0, wins=0, wr=0, ev=0, pf=0, avg_risk_pts=0, avg_rr=0,
                    avg_mae=None, avg_mfe=None, avg_mae_hr=None, avg_mfe_hr=None)
    wins   = int(g['win'].sum())
    wr     = round(wins / n, 4)
    ev     = round(float(g['r'].sum()) / n, 3)
    win_r  = float(g.loc[g['win'] == 1, 'r'].sum())
    loss_r = float(abs(g.loc[g['win'] == 0, 'r'].sum()))
    pf     = round(win_r / max(loss_r, 0.001), 3)
    avg_rr = round(win_r / max(wins, 1), 2)
    ar     = round(float(g['risk_pts'].mean()), 1) \
             if 'risk_pts' in g.columns and g['risk_pts'].notna().any() else 0
    _mae = g['mae_pct'].dropna() if 'mae_pct' in g.columns else None
    _mfe = g['mfe_pct'].dropna() if 'mfe_pct' in g.columns else None
    avg_mae = round(float(_mae.mean()), 4) if _mae is not None and len(_mae) > 0 else None
    avg_mfe = round(float(_mfe.mean()), 4) if _mfe is not None and len(_mfe) > 0 else None
    _mae_hr = g['mae_pct_hr'].dropna() if 'mae_pct_hr' in g.columns else None
    _mfe_hr = g['mfe_pct_hr'].dropna() if 'mfe_pct_hr' in g.columns else None
    avg_mae_hr = round(float(_mae_hr.mean()), 4) if _mae_hr is not None and len(_mae_hr) > 0 else None
    avg_mfe_hr = round(float(_mfe_hr.mean()), 4) if _mfe_hr is not None and len(_mfe_hr) > 0 else None
    return dict(n=n, wins=wins, wr=wr, ev=ev, pf=pf, avg_risk_pts=ar, avg_rr=avg_rr,
                avg_mae=avg_mae, avg_mfe=avg_mfe, avg_mae_hr=avg_mae_hr, avg_mfe_hr=avg_mfe_hr)


# ── Distribution helpers ─────────────────────────────────────────────────────
def _dist_stats(vals_series, n_bins=30):
    vals = vals_series.dropna()
    vals = vals[vals > 0]
    if len(vals) == 0:
        return {}
    counts, edges = np.histogram(vals, bins=n_bins)
    hist = [{'lo': round(float(edges[i]), 4),
             'hi': round(float(edges[i+1]), 4),
             'n':  int(counts[i])} for i in range(len(counts))]
    mode_bucket = max(hist, key=lambda x: x['n'])
    mode_val = round((mode_bucket['lo'] + mode_bucket['hi']) / 2, 4)
    return dict(
        count=int(len(vals)), min=round(float(vals.min()), 4),
        p10=round(float(vals.quantile(.10)), 4),
        p25=round(float(vals.quantile(.25)), 4),
        p50=round(float(vals.quantile(.50)), 4),
        p75=round(float(vals.quantile(.75)), 4),
        p90=round(float(vals.quantile(.90)), 4),
        p95=round(float(vals.quantile(.95)), 4),
        p99=round(float(vals.quantile(.99)), 4),
        max=round(float(vals.max()), 4),
        mean=round(float(vals.mean()), 4),
        std=round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0,
        mode=mode_val, hist=hist,
    )


def _lognorm_fit(vals_np):
    lv = np.log(vals_np[vals_np > 0])
    if len(lv) < 5:
        return {}
    mu    = float(lv.mean())
    sigma = float(lv.std(ddof=1))
    n     = len(vals_np)
    probs = (np.arange(1, n + 1) - 0.5) / n
    theoretical = np.exp(mu + sigma * _scipy_stats.norm.ppf(probs))
    empirical   = np.sort(vals_np)
    r = float(np.corrcoef(empirical, theoretical)[0, 1]) if len(empirical) > 1 else 0.0
    return dict(
        mu=round(mu, 4), sigma=round(sigma, 4),
        implied_median=round(float(np.exp(mu)), 4),
        implied_mean=round(float(np.exp(mu + sigma**2 / 2)), 4),
        implied_mode=round(float(np.exp(mu - sigma**2)), 4),
        goodness=round(r, 4),
    )


def _clusters(vals, n):
    p33 = float(vals.quantile(0.33))
    p75 = float(vals.quantile(0.75))
    tiers = [
        (0, p33, 'Tight', '0 → p33'),
        (p33, p75, 'Moderate', 'p33 → p75'),
        (p75, float('inf'), 'Wide', 'p75 → max'),
    ]
    out = []
    for lo, hi, label, rng in tiers:
        mask = (vals >= lo) & (vals < hi) if hi < float('inf') else (vals >= lo)
        cv = vals[mask]
        out.append(dict(
            label=label, range=rng, n=int(len(cv)),
            pct_of_trades=round(len(cv) / max(n, 1) * 100, 1),
            mean=round(float(cv.mean()), 4) if len(cv) else 0,
            median=round(float(cv.median()), 4) if len(cv) else 0,
            max=round(float(cv.max()), 4) if len(cv) else 0,
        ))
    return out


def _build_excursion_heatmap(wl, col, n_bins=20):
    vals = wl[[col, 'dow']].dropna()
    vals = vals[vals[col] >= 0]
    if len(vals) < 5:
        return {'grid': [], 'val_max': 0.5, 'labels': _DOW_LABELS, 'n': 0}
    val_max = float(vals[col].quantile(0.95)) or 0.5
    grid = [[0] * n_bins for _ in range(5)]
    for row in vals.itertuples():
        dow_idx = _DOW_ORDER.index(int(row.dow)) if int(row.dow) in _DOW_ORDER else None
        if dow_idx is None:
            continue
        xi = min(int(getattr(row, col) / val_max * n_bins), n_bins - 1)
        grid[dow_idx][xi] += 1
    return {'grid': grid, 'val_max': round(val_max, 4), 'labels': _DOW_LABELS, 'n': len(vals)}


def _full_mae_stats(wl, ce=None, n_bins=50):
    vals = wl['mae_pct'].dropna()
    vals = vals[vals > 0]
    n = len(vals)
    if n < 20:
        return None
    p99_val = float(vals.quantile(0.99))
    clipped = vals[vals <= p99_val]
    counts_h, edges_h = np.histogram(clipped, bins=n_bins)
    mode_idx = int(np.argmax(counts_h))
    mode_v   = round((float(edges_h[mode_idx]) + float(edges_h[mode_idx + 1])) / 2, 4)
    pct_levels = [5,10,15,20,25,30,35,40,50,60,65,70,75,80,85,90,95,99]
    percentiles = {f'p{p}': round(float(vals.quantile(p / 100)), 4) for p in pct_levels}
    raw_thresholds = [float(vals.quantile(p / 100)) for p in [5,10,15,20,25,30,35,40,50,60,70,80,90,95]]
    thresholds = sorted({round(t, 4) for t in raw_thresholds})
    sl_sweep = []
    best_opt = None; _opt_fallback = None
    for thr in thresholds:
        touched = wl[wl['mae_pct'] >= thr]
        if len(touched) == 0:
            continue
        nt = len(touched)
        n_win  = int((touched['outcome'] == 'WIN').sum())
        n_loss = int((touched['outcome'] == 'LOSS').sum())
        p_rec = round(n_win / nt, 4)
        p_ko  = round(n_loss / nt, 4)
        exc   = round(nt / n * 100, 1)
        sl_sweep.append(dict(threshold=thr, exceed_pct=exc, p_recovered=p_rec, p_ko=p_ko))
        if best_opt is None and p_ko >= 0.70:
            best_opt = thr
        if _opt_fallback is None and p_ko >= 0.50:
            _opt_fallback = thr
    if best_opt is None:
        best_opt = _opt_fallback
    return dict(
        n=n, mean=round(float(vals.mean()), 4), median=round(float(vals.median()), 4),
        std=round(float(vals.std(ddof=1)), 4), mode=mode_v,
        skewness=round(float(_scipy_stats.skew(vals)), 3),
        kurtosis=round(float(_scipy_stats.kurtosis(vals)), 3),
        percentiles=percentiles, lognorm=_lognorm_fit(vals.values),
        clusters=_clusters(vals, n),
        histogram=dict(edges=[round(float(e), 4) for e in edges_h],
                       counts=[int(c) for c in counts_h]),
        sl_sweep=sl_sweep, opt_sl=best_opt, ce=ce,
    )


def _full_mfe_stats(wl, n_bins=50):
    vals = wl['mfe_pct'].dropna()
    vals = vals[vals > 0]
    n = len(vals)
    if n < 20:
        return None
    p99_val = float(vals.quantile(0.99))
    clipped = vals[vals <= p99_val]
    counts_h, edges_h = np.histogram(clipped, bins=n_bins)
    mode_idx = int(np.argmax(counts_h))
    mode_v   = round((float(edges_h[mode_idx]) + float(edges_h[mode_idx + 1])) / 2, 4)
    pct_levels = [5,10,15,20,25,30,35,40,50,60,65,70,75,80,85,90,95,99]
    percentiles = {f'p{p}': round(float(vals.quantile(p / 100)), 4) for p in pct_levels}
    p33 = float(vals.quantile(0.33))
    p75 = float(vals.quantile(0.75))
    mfe_tiers = [
        (0, p33, 'Small', '0 → p33'),
        (p33, p75, 'Moderate', 'p33 → p75'),
        (p75, float('inf'), 'Large', 'p75 → max'),
    ]
    clusters = []
    for lo, hi, label, rng in mfe_tiers:
        mask = (vals >= lo) & (vals < hi) if hi < float('inf') else (vals >= lo)
        cv = vals[mask]
        clusters.append(dict(
            label=label, range=rng, n=int(len(cv)),
            pct_of_trades=round(len(cv) / max(n, 1) * 100, 1),
            mean=round(float(cv.mean()), 4) if len(cv) else 0,
            median=round(float(cv.median()), 4) if len(cv) else 0,
            max=round(float(cv.max()), 4) if len(cv) else 0,
        ))
    net_r_col = 'net_r' if 'net_r' in wl.columns else None
    ev_base = round(float(wl[net_r_col].mean()), 4) if net_r_col else None
    avg_loss = float(wl.loc[wl[net_r_col] < 0, net_r_col].mean()) \
        if net_r_col and (wl[net_r_col] < 0).any() else -1.0
    raw_trigs = [float(vals.quantile(p / 100)) for p in [5,10,15,20,25,30,35,40,50,60,70,80,90]]
    triggers = sorted({round(t, 4) for t in raw_trigs})
    be_triggers = []
    ptq_level = None; ptq_reach_rate = None
    _ptq_fallback = None; _ptq_fallback_rr = None
    for thr in triggers:
        reached = wl[wl['mfe_pct'] >= thr]
        if len(reached) == 0:
            continue
        nr = len(reached)
        reach_rate = round(nr / n * 100, 1)
        if net_r_col:
            n_pos = int((reached[net_r_col] > 0).sum())
        else:
            n_pos = int((reached['outcome'] == 'WIN').sum())
        n_neg = nr - n_pos
        p_pos = round(n_pos / nr, 4)
        n_rescued = n_neg
        ev_delta = round(n_rescued / n * abs(avg_loss), 4)
        new_ev = round((ev_base or 0) + ev_delta, 4)
        be_triggers.append(dict(
            trigger_pct=thr, reach_rate=reach_rate, p_pos_given=p_pos,
            n_rescued=n_rescued, ev_delta=ev_delta, new_ev=new_ev,
        ))
        if ptq_level is None and p_pos >= 0.70:
            ptq_level = thr; ptq_reach_rate = reach_rate
        if _ptq_fallback is None and p_pos >= 0.50:
            _ptq_fallback = thr; _ptq_fallback_rr = reach_rate
    if ptq_level is None and _ptq_fallback is not None:
        ptq_level = _ptq_fallback; ptq_reach_rate = _ptq_fallback_rr
    return dict(
        n=n, mean=round(float(vals.mean()), 4), median=round(float(vals.median()), 4),
        std=round(float(vals.std(ddof=1)), 4), mode=mode_v,
        skewness=round(float(_scipy_stats.skew(vals)), 3),
        kurtosis=round(float(_scipy_stats.kurtosis(vals)), 3),
        percentiles=percentiles, lognorm=_lognorm_fit(vals.values),
        clusters=clusters,
        histogram=dict(edges=[round(float(e), 4) for e in edges_h],
                       counts=[int(c) for c in counts_h]),
        be_triggers=be_triggers, ptq_level=ptq_level, ptq_reach_rate=ptq_reach_rate,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  FILTER IMPACT
# ═══════════════════════════════════════════════════════════════════════════════
def compute_filter_impact(df_raw):
    """Cumulative filter removal analysis for Q3 Inverse."""
    total = len(df_raw)
    filters = [
        ('TIME_DISTORTION',  'Time Distortion (choppy leg)'),
        ('NO_KICKOFF',       'No Kick-Off Condition'),
        ('NO_IFVG',          'No Inverse FVG'),
        ('WRONG_ZONE',       'IFVG in Wrong Zone'),
        ('NO_RETRACEMENT',   'No 50% Retracement'),
        ('ACTIVE_TRADE',     'Active Trade Blocking'),
    ]
    impact = []
    # Baseline: all rows
    valid = df_raw[df_raw['rejected_by'] == '']
    wl = valid[valid['outcome'].isin(['WIN', 'LOSS'])]
    if len(wl) > 0:
        w = (wl['outcome'] == 'WIN').sum()
        impact.append(dict(
            label='Baseline (all valid setups)', filter_code='',
            n=len(wl), wr=round(w / len(wl), 4),
            ev=round(float(wl['r'].sum()) / len(wl), 3),
            pf=round(float(wl.loc[wl['outcome'] == 'WIN', 'r'].sum()) /
                     max(abs(float(wl.loc[wl['outcome'] == 'LOSS', 'r'].sum())), 0.001), 3),
            removed=0,
        ))

    removed_accum = 0
    for fcode, flabel in filters:
        cnt = int((df_raw['rejected_by'] == fcode).sum())
        removed_accum += cnt
        impact.append(dict(
            label=f'{flabel}', filter_code=fcode,
            n=cnt, wr=None, ev=None, pf=None,
            removed=cnt,
        ))
    return impact


# ═══════════════════════════════════════════════════════════════════════════════
#  BUILD MODEL STATS
# ═══════════════════════════════════════════════════════════════════════════════
def build_model_stats(df_raw, trading_days, table):
    """Build full statistics dict for a single model."""
    df = df_raw[df_raw['rejected_by'] == ''].copy()
    wl = df[df['outcome'].isin(['WIN', 'LOSS'])].copy()

    if len(wl) == 0:
        print("   ⚠  No WIN/LOSS trades — returning empty stats")
        return {'meta': {'total_wl': 0}, 'by_hour': [], 'by_dow': []}

    wl['win'] = (wl['outcome'] == 'WIN').astype(int)
    # Net R for MFE analysis
    if 'net_r' not in wl.columns:
        wl['net_r'] = wl['r']

    # ── Hourly-normalized MAE/MFE ────────────────────────────────────────────
    wl['mae_pts'] = wl['mae_pct'] / 100.0 * wl['entry_price']
    wl['mfe_pts'] = wl['mfe_pct'] / 100.0 * wl['entry_price']
    wl['mae_pct_hr'] = np.where(
        wl['hour_range_pts'] > 0,
        wl['mae_pts'] / wl['hour_range_pts'] * 100, 0)
    wl['mfe_pct_hr'] = np.where(
        wl['hour_range_pts'] > 0,
        wl['mfe_pts'] / wl['hour_range_pts'] * 100, 0)

    # ── Breakdowns ───────────────────────────────────────────────────────────
    by_hour = []
    for (hr, direction), g in wl.groupby(['hr', 'direction']):
        s = agg(g)
        if s['n'] >= 3:
            s.update(hr=int(hr), direction=direction,
                     hr_label=HR_LABELS.get(int(hr), f'{int(hr):02d}:00'))
            by_hour.append(s)

    by_session = []
    for (sess, direction), g in wl.groupby(['session', 'direction']):
        s = agg(g); s.update(session=sess, direction=direction)
        by_session.append(s)

    by_dow = []
    for (dow, direction), g in wl.groupby(['dow', 'direction']):
        s = agg(g)
        if s['n'] >= 3:
            s.update(dow=int(dow), dow_name=DOW_NAMES.get(int(dow), '?'),
                     direction=direction)
            by_dow.append(s)

    heatmap = []
    for (hr, dow), g in wl.groupby(['hr', 'dow']):
        s = agg(g)
        if s['n'] >= 2:
            s.update(hr=int(hr), dow=int(dow), dow_name=DOW_NAMES.get(int(dow), '?'))
            heatmap.append(s)

    combos = []
    for (hr, dow, direction), g in wl.groupby(['hr', 'dow', 'direction']):
        s = agg(g)
        if s['n'] >= 3:
            dn = DOW_NAMES.get(int(dow), '?')
            s.update(hr=int(hr), dow=int(dow), dow_name=dn, direction=direction,
                     label=f"{dn} {int(hr):02d}:00 {direction}")
            combos.append(s)
    combos.sort(key=lambda x: x['ev'], reverse=True)

    by_year = []
    for yr, g in wl.groupby('yr'):
        s = agg(g); s.update(yr=int(yr))
        by_year.append(s)

    # ── by_cycle (Q3 window breakdown) ───────────────────────────────────────
    by_cycle = []
    for (cn, direction), g in wl.groupby(['cycle_num', 'direction']):
        s = agg(g)
        s.update(cycle_num=int(cn), cycle_label=CYCLE_LABELS.get(int(cn), '?'),
                 direction=direction)
        by_cycle.append(s)

    # ── by_kickoff ───────────────────────────────────────────────────────────
    by_kickoff = []
    for kt, g in wl.groupby('kickoff_type'):
        s = agg(g); s.update(kickoff_type=kt)
        by_kickoff.append(s)

    # ── R-distribution ───────────────────────────────────────────────────────
    target_r = TP1_BPS / STOP_BPS  # 1.25
    h_r = target_r / 2
    r_buckets = [
        ('Loss',                 lambda r: r < 0),
        (f'0–{h_r:.2g}R',       lambda r: (0 <= r) & (r < h_r)),
        (f'{h_r:.2g}–{target_r:.2g}R', lambda r: (h_r <= r) & (r < target_r * 1.05)),
        (f'{target_r:.2g}R',     lambda r: (target_r * 0.95 <= r) & (r <= target_r * 1.15)),
        (f'>{target_r:.2g}R',    lambda r: r > target_r * 1.05),
    ]
    df_r = df[df['outcome'] != 'INVALID'].copy()
    r_hist = [{'bucket': lbl, 'n': int(fn(df_r['r']).sum())} for lbl, fn in r_buckets]

    dir_summary = []
    for direction, g in wl.groupby('direction'):
        s = agg(g); s.update(direction=direction)
        dir_summary.append(s)

    # ── MAE / MFE legacy ─────────────────────────────────────────────────────
    mae = wl['mae_pct'].dropna()
    mfe = wl['mfe_pct'].dropna()
    mae_dist_legacy = dict(
        median=round(float(mae.median()), 4) if len(mae) else 0,
        p80=round(float(mae.quantile(.80)), 4) if len(mae) else 0,
        p90=round(float(mae.quantile(.90)), 4) if len(mae) else 0,
        mean=round(float(mae.mean()), 4) if len(mae) else 0,
        **{f'ext_{k}': v for k, v in _dist_stats(mae).items()},
    )
    mfe_dist_legacy = dict(
        median=round(float(mfe.median()), 4) if len(mfe) else 0,
        p80=round(float(mfe.quantile(.80)), 4) if len(mfe) else 0,
        p90=round(float(mfe.quantile(.90)), 4) if len(mfe) else 0,
        mean=round(float(mfe.mean()), 4) if len(mfe) else 0,
        **{f'ext_{k}': v for k, v in _dist_stats(mfe).items()},
    )

    rp = wl['risk_pts'].dropna()
    risk_dist = dict(
        mean=round(float(rp.mean()), 1) if len(rp) else 0,
        median=round(float(rp.median()), 1) if len(rp) else 0,
        p25=round(float(rp.quantile(.25)), 1) if len(rp) else 0,
        p75=round(float(rp.quantile(.75)), 1) if len(rp) else 0,
        p90=round(float(rp.quantile(.90)), 1) if len(rp) else 0,
        max=round(float(rp.max()), 1) if len(rp) else 0,
    )

    overall = agg(wl)
    spd = round(len(df) / max(trading_days, 1), 2)

    filter_impact = compute_filter_impact(df_raw)

    # ── Recent trades ─────────────────────────────────────────────────��──────
    recent_cols = ['date', 'direction', 'hr', 'mn', 'session', 'dow',
                   'entry_price', 'stop_price', 'target_price', 'risk_pts',
                   'r', 'outcome', 'mae_pct', 'mfe_pct',
                   'cycle_num', 'kickoff_type', 'ifvg_top', 'ifvg_bottom']
    avail_cols = [c for c in recent_cols if c in wl.columns]
    recent_rows = wl[avail_cols].sort_values('date', ascending=False).copy()
    recent_rows['dow_name'] = recent_rows['dow'].map(
        lambda d: DOW_NAMES.get(int(d), '?'))
    recent_trades = recent_rows.to_dict('records')
    for t in recent_trades:
        t['date'] = str(t['date'])[:10]
        for k in ('dow', 'hr', 'mn', 'cycle_num'):
            if k in t and t[k] is not None:
                t[k] = int(t[k])
        for k in ('entry_price', 'stop_price', 'target_price', 'risk_pts', 'r',
                   'ifvg_top', 'ifvg_bottom'):
            if k in t and t[k] is not None:
                t[k] = round(float(t[k]), 2)
        for k in ('mae_pct', 'mfe_pct'):
            if k in t and t[k] is not None:
                t[k] = round(float(t[k]), 4)

    # ── Risk stats / equity ──────────────────────────────────────────────────
    wl_sorted = wl.sort_values('date')
    outcomes_seq = wl_sorted['win'].tolist()

    def _max_consec(seq, val):
        mx = cur = 0
        for v in seq:
            cur = cur + 1 if v == val else 0
            mx = max(mx, cur)
        return mx

    rs_max_cw = _max_consec(outcomes_seq, 1)
    rs_max_cl = _max_consec(outcomes_seq, 0)

    rr_actual = TP1_BPS / STOP_BPS  # 1.25
    wins_df   = wl_sorted[wl_sorted['win'] == 1]
    losses_df = wl_sorted[wl_sorted['win'] == 0]
    avg_win_r  = round(float(wins_df['r'].mean()), 4) if len(wins_df) else rr_actual
    avg_loss_r = round(float(losses_df['r'].mean()), 4) if len(losses_df) else -1.0
    avg_win_usd  = round(avg_win_r * RISK_PER_TRADE, 2)
    avg_loss_usd = round(avg_loss_r * RISK_PER_TRADE, 2)

    entry_col = wl_sorted['entry_price'].replace(0, np.nan).dropna()
    rp_col = wl_sorted.loc[entry_col.index, 'risk_pts']
    sl_pct_val = round(float((rp_col / entry_col * 100).mean()), 4) if len(entry_col) else None
    tp_pct_val = round(sl_pct_val * rr_actual, 4) if sl_pct_val else None

    eq = float(ACCOUNT_SIZE)
    peak_eq = eq
    min_eq = eq
    max_dd_abs = 0.0
    daily_pnl = {}
    for _, row in wl_sorted.iterrows():
        r_val = row['r']
        if r_val is not None and not np.isnan(r_val):
            trade_pnl = float(r_val) * RISK_PER_TRADE
            eq += trade_pnl
            if eq < min_eq:  min_eq = eq
            if eq > peak_eq: peak_eq = eq
            dd = (peak_eq - eq) / peak_eq if peak_eq > 0 else 0.0
            if dd > max_dd_abs: max_dd_abs = dd
            try:
                td = str(row['date'])[:10]
                if td: daily_pnl[td] = daily_pnl.get(td, 0.0) + trade_pnl
            except Exception:
                pass

    min_eq = round(min_eq, 2)
    max_dd_pct = round(max_dd_abs * 100, 2)
    total_pnl_usd = round(eq - ACCOUNT_SIZE, 2)
    blown = min_eq <= 0.0

    if len(daily_pnl) > 1:
        dpnl_arr = np.array(list(daily_pnl.values()))
        sharpe_val = round(float(dpnl_arr.mean() / dpnl_arr.std(ddof=1) * np.sqrt(252)), 2) \
            if dpnl_arr.std(ddof=1) > 0 else None
    else:
        sharpe_val = None

    risk_stats = {
        'account_size': ACCOUNT_SIZE, 'risk_per_trade': RISK_PER_TRADE,
        'trades': overall['n'], 'wins': overall['wins'],
        'losses': overall['n'] - overall['wins'], 'be_count': 0,
        'avg_win_usd': avg_win_usd, 'avg_loss_usd': avg_loss_usd,
        'blown': blown, 'min_equity_usd': min_eq,
        'max_consec_wins': rs_max_cw, 'max_consec_losses': rs_max_cl,
        'sl_pct': sl_pct_val, 'tp_pct': tp_pct_val,
        'max_dd_pct': max_dd_pct, 'total_pnl_usd': total_pnl_usd,
        'sharpe': sharpe_val,
    }

    # CE
    _pf = overall['pf']
    _n_total = risk_stats['trades']
    _ev_dollar = (avg_win_usd * risk_stats['wins'] + avg_loss_usd * risk_stats['losses']) / _n_total \
        if _n_total > 0 else 0
    _ev_r = _ev_dollar / RISK_PER_TRADE if RISK_PER_TRADE > 0 else 0
    ce = round(_ev_r * _pf, 6) if _pf and _n_total > 0 else None
    risk_stats['ce'] = ce

    # Rich distributions
    rich_mae = _full_mae_stats(wl, ce=ce)
    rich_mfe = _full_mfe_stats(wl)
    wins_only = wl[wl['win'] == 1].copy()
    losses_only = wl[wl['win'] == 0].copy()
    rich_mae_wins = _full_mae_stats(wins_only, ce=ce) if len(wins_only) > 10 else None
    rich_mfe_wins = _full_mfe_stats(wins_only) if len(wins_only) > 10 else None
    rich_mae_losses = _full_mae_stats(losses_only, ce=ce) if len(losses_only) > 10 else None
    rich_mfe_losses = _full_mfe_stats(losses_only) if len(losses_only) > 10 else None

    # MAE bell curve
    mae_vals = wl_sorted['mae_pct'].dropna()
    mae_vals = mae_vals[mae_vals > 0]
    if len(mae_vals) > 1 and mae_vals.std() > 0:
        mae_mu = float(mae_vals.mean())
        mae_sd = float(mae_vals.std(ddof=1))
        mae_np = mae_vals.values
        risk_stats['mae_bell'] = {
            'mean': round(mae_mu, 4), 'std': round(mae_sd, 4),
            'plus_1s': round(mae_mu + mae_sd, 4),
            'plus_2s': round(mae_mu + 2.0 * mae_sd, 4),
            'cov_1s': round(float(np.mean(mae_np <= mae_mu + mae_sd)) * 100, 1),
            'cov_2s': round(float(np.mean(mae_np <= mae_mu + 2.0 * mae_sd)) * 100, 1),
        }
    else:
        risk_stats['mae_bell'] = None

    # Structural stats (TP1 + runner)
    structural_stats = None
    if 'tp1_hit' in wl.columns:
        tp1_rate   = round(float(wl['tp1_hit'].mean()), 4)
        tp1_trades = wl[wl['tp1_hit'] == True]
        runner_col = tp1_trades['runner_exit_r'].dropna() if 'runner_exit_r' in tp1_trades.columns else pd.Series(dtype=float)
        runner_ran = runner_col[runner_col > 0]
        structural_stats = {
            'tp1_hit_rate': tp1_rate,
            'runner_ran_further_rate': round(float(len(runner_ran) / max(len(runner_col), 1)), 4),
            'runner_stats': _dist_stats(runner_col),
            'runner_ran_stats': _dist_stats(runner_ran),
        }

    # Breakeven WR:  wr × net_r_win = (1-wr) × 1.0  →  wr = 1 / (1 + 1.25) ≈ 0.4444
    be_wr = round(1.0 / (1.0 + rr_actual), 4)

    # ── by_tf slices ─────────────────────────────────────────────────────────
    by_tf = _compute_by_tf(wl, wl_sorted)

    return {
        'meta': {
            'model_key': 'Q3_INVERSE',
            'full_key': 'Q3_INVERSE',
            'profile_key': 'q3_8bps',
            'profile_type': 'structural',
            'model_label': 'Q3 Inverse · IFVG · NY Session',
            'instrument': table.split('_')[0].upper(),
            'date_range': f"{str(df['date'].min())[:10]} – {str(df['date'].max())[:10]}"
                          if len(df) else '—',
            'trading_days': trading_days,
            'total_raw': len(df_raw),
            'total_wl': overall['n'],
            'total_expired': int((df['outcome'] == 'EXPIRED').sum()),
            'win_rate': overall['wr'],
            'ev_per_trade': overall['ev'],
            'profit_factor': overall['pf'],
            'avg_risk_pts': overall['avg_risk_pts'],
            'setups_per_day_ny': spd,
            'risk_breakeven_wr': be_wr,
            'rr_target': rr_actual,
            'stop_mult': 1.0,
            'target_mult': rr_actual,
            **{f'risk_{k}': v for k, v in risk_dist.items()},
            **{f'mae_{k}': v for k, v in mae_dist_legacy.items()},
            **{f'mfe_{k}': v for k, v in mfe_dist_legacy.items()},
        },
        'by_hour': by_hour,
        'by_session': by_session,
        'by_dow': by_dow,
        'heatmap': heatmap,
        'top_combos': combos[:15],
        'worst_combos': sorted(combos, key=lambda x: x['ev'])[:5],
        'by_year': by_year,
        'by_cycle': by_cycle,
        'by_kickoff': by_kickoff,
        'r_hist': r_hist,
        'dir_summary': dir_summary,
        'risk_dist': risk_dist,
        'filter_impact': filter_impact,
        'mae_dist': mae_dist_legacy,
        'mfe_dist': mfe_dist_legacy,
        'rich_mae': rich_mae,
        'rich_mfe': rich_mfe,
        'rich_mae_wins': rich_mae_wins,
        'rich_mfe_wins': rich_mfe_wins,
        'rich_mae_losses': rich_mae_losses,
        'rich_mfe_losses': rich_mfe_losses,
        'mae_heatmap': _build_excursion_heatmap(wl, 'mae_pct'),
        'mfe_heatmap': _build_excursion_heatmap(wl, 'mfe_pct'),
        'recent_trades': recent_trades,
        'risk_stats': risk_stats,
        'structural_stats': structural_stats,
        'by_tf': by_tf,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  BY-TF SLICES (2y, 1y, 6m, 3m, 1m)
# ═══════════════════════════════════════════════════════════════════════════════
def _compute_by_tf(wl, wl_sorted):
    """Build compact stats for timeframe slices (2y, 1y, 6m, 3m, 1m)."""
    if len(wl) == 0:
        return {}

    max_date = pd.Timestamp(str(wl_sorted['date'].max())[:10])
    slices = {
        '2y': max_date - pd.DateOffset(years=2),
        '1y': max_date - pd.DateOffset(years=1),
        '6m': max_date - pd.DateOffset(months=6),
        '3m': max_date - pd.DateOffset(months=3),
        '1m': max_date - pd.DateOffset(months=1),
    }

    by_tf = {}
    for tf_label, cutoff in slices.items():
        cutoff_str = cutoff.strftime('%Y-%m-%d')
        sub = wl[wl['date'].astype(str).str[:10] >= cutoff_str].copy()
        if len(sub) < 5:
            continue

        sub_sorted = sub.sort_values('date')
        sub_overall = agg(sub)

        sub_by_hour = []
        for (hr, direction), g in sub.groupby(['hr', 'direction']):
            s = agg(g)
            if s['n'] >= 2:
                s.update(hr=int(hr), direction=direction,
                         hr_label=HR_LABELS.get(int(hr), f'{int(hr):02d}:00'))
                sub_by_hour.append(s)

        sub_by_session = []
        for (sess, direction), g in sub.groupby(['session', 'direction']):
            s = agg(g); s.update(session=sess, direction=direction)
            sub_by_session.append(s)

        sub_by_dow = []
        for (dow, direction), g in sub.groupby(['dow', 'direction']):
            s = agg(g)
            if s['n'] >= 2:
                s.update(dow=int(dow), dow_name=DOW_NAMES.get(int(dow), '?'),
                         direction=direction)
                sub_by_dow.append(s)

        sub_dir = []
        for direction, g in sub.groupby('direction'):
            s = agg(g); s.update(direction=direction)
            sub_dir.append(s)

        sub_by_year = []
        for yr, g in sub.groupby('yr'):
            s = agg(g); s.update(yr=int(yr))
            sub_by_year.append(s)

        sub_by_cycle = []
        for (cn, direction), g in sub.groupby(['cycle_num', 'direction']):
            s = agg(g)
            s.update(cycle_num=int(cn), cycle_label=CYCLE_LABELS.get(int(cn), '?'),
                     direction=direction)
            sub_by_cycle.append(s)

        # Recent trades for this slice
        recent_cols = ['date', 'direction', 'hr', 'mn', 'session', 'dow',
                       'entry_price', 'risk_pts', 'r', 'outcome', 'mae_pct', 'mfe_pct',
                       'cycle_num', 'kickoff_type']
        avail = [c for c in recent_cols if c in sub.columns]
        sub_recent = sub_sorted[avail].tail(200).to_dict('records')
        for t in sub_recent:
            t['date'] = str(t['date'])[:10]
            for k in ('dow', 'hr', 'mn', 'cycle_num'):
                if k in t and t[k] is not None: t[k] = int(t[k])
            for k in ('entry_price', 'risk_pts', 'r'):
                if k in t and t[k] is not None: t[k] = round(float(t[k]), 2)
            for k in ('mae_pct', 'mfe_pct'):
                if k in t and t[k] is not None: t[k] = round(float(t[k]), 4)

        by_tf[tf_label] = {
            'meta': {
                'total_wl': sub_overall['n'],
                'win_rate': sub_overall['wr'],
                'ev_per_trade': sub_overall['ev'],
                'profit_factor': sub_overall['pf'],
                'date_range': f"{cutoff_str} – {max_date.strftime('%Y-%m-%d')}",
                'rr_target': TP1_BPS / STOP_BPS,
            },
            'by_hour': sub_by_hour,
            'by_session': sub_by_session,
            'by_dow': sub_by_dow,
            'dir_summary': sub_dir,
            'by_year': sub_by_year,
            'by_cycle': sub_by_cycle,
            'recent_trades': sub_recent,
            'mae_heatmap': _build_excursion_heatmap(sub, 'mae_pct'),
            'mfe_heatmap': _build_excursion_heatmap(sub, 'mfe_pct'),
        }
    return by_tf


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description='Q3 Inverse IFVG Backtest Engine')
    parser.add_argument('--db', type=str, default=str(DB_PATH))
    parser.add_argument('--table', type=str, default=TABLE)
    parser.add_argument('--output', type=str, default=str(OUT_PATH))
    args = parser.parse_args()

    con = connect(args.db)
    df_1m_full, df_1m_rth = load_1m(con, args.table)
    trading_days = df_1m_rth['trade_date'].nunique()

    # Resample for HTF PD arrays
    print("[1b] Resampling ...")
    df_5m  = resample(df_1m_rth, 5,  '5min')
    df_15m = resample(df_1m_rth, 15, '15min')

    # Convert to numpy
    print("[1c] Converting to numpy arrays ...")
    m1_arrs    = df_1m_to_arrays(df_1m_rth)
    arrs_5m    = df_to_arrays(df_5m)
    arrs_15m   = df_to_arrays(df_15m)

    # Precompute caches
    print("[1d] Precomputing time levels + hourly ranges ...")
    time_levels_cache = precompute_time_levels(m1_arrs)
    hr_range_cache    = precompute_hourly_ranges(m1_arrs)

    # ══════════════════════════════════════════════════════════════════════════
    #  PROFILE 1: q3_8bps — original 3 NY cycles, 8 BPS stop, 10 BPS TP1
    # ══════════════════════════════════════════════════════════════════════════
    print("\n[P1] Profile: q3_8bps (Cycles 10-12, 8 BPS stop) ...")
    all_rows_p1, pending_p1 = detect_q3_setups(
        m1_arrs, arrs_5m, arrs_15m, time_levels_cache, hr_range_cache,
        cycle_defs=CYCLE_DEFS_8BPS)

    print(f"[P1] Resolving {len(pending_p1)} trades ...")
    results_p1 = resolve_outcomes_q3(m1_arrs, pending_p1)

    for i, (outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r) in enumerate(results_p1):
        row_idx = pending_p1[i]['row_idx']
        row = all_rows_p1[row_idx]
        row['outcome']       = outcome
        row['r']             = net_r
        row['mae_pct']       = mae_pct
        row['mfe_pct']       = mfe_pct
        row['tp1_hit']       = tp1_hit
        row['runner_exit_r'] = runner_exit_r
        hr_rng = pending_p1[i]['hour_range_pts']
        entry_p = row['entry_price']
        if hr_rng > 0 and entry_p > 0:
            row['mae_pct_hr'] = round(mae_pct / 100.0 * entry_p / hr_rng * 100, 4)
            row['mfe_pct_hr'] = round(mfe_pct / 100.0 * entry_p / hr_rng * 100, 4)

    print("[P1] Building statistics ...")
    df_p1 = pd.DataFrame(all_rows_p1)
    stats_p1 = build_model_stats(df_p1, trading_days, args.table)

    # ══════════════════════════════════════════════════════════════════════════
    #  PROFILE 2: structural_lon_ny — Cycles 7-15, swing stop, hierarchy TP
    # ══════════════════════════════════════════════════════════════════════════
    print("\n[P2] Profile: structural_lon_ny (Cycles 7-15, swing stop) ...")

    # Need full-day data for London cycles (3:45 AM start)
    # Use df_1m_full instead of df_1m_rth for London hours
    m1_full_arrs = df_1m_to_arrays(df_1m_full)

    # Resample from full data for London hours
    df_5m_full  = resample(df_1m_full, 5,  '5min_full')
    df_15m_full = resample(df_1m_full, 15, '15min_full')
    arrs_5m_full  = df_to_arrays(df_5m_full)
    arrs_15m_full = df_to_arrays(df_15m_full)

    time_levels_cache_full = precompute_time_levels(m1_full_arrs)
    hr_range_cache_full    = precompute_hourly_ranges(m1_full_arrs)

    all_rows_p2, pending_p2 = detect_q3_setups(
        m1_full_arrs, arrs_5m_full, arrs_15m_full,
        time_levels_cache_full, hr_range_cache_full,
        cycle_defs=CYCLE_DEFS_STRUCTURAL)

    # For structural profile: recompute stop and target from swing + hierarchy
    print(f"[P2] Recomputing swing stops + hierarchy targets for {len(pending_p2)} trades ...")
    for i, pend in enumerate(pending_p2):
        row = all_rows_p2[pend['row_idx']]
        direction  = row['direction']
        entry_price = row['entry_price']
        leg_high   = row.get('leg_high')
        leg_low    = row.get('leg_low')

        # Swing-based stop: nearest swing high/low to FVG formation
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

        # Hierarchy target
        entry_idx = int(np.searchsorted(m1_full_arrs['ts_ns'], pend['entry_ts_ns'], side='left'))
        d_mask = np.array([str(d)[:10] == row['date'] for d in m1_full_arrs['trade_date']])
        d_indices = np.where(d_mask)[0]
        day_start_p2 = int(d_indices[0]) if len(d_indices) else entry_idx - 60
        day_end_p2   = int(d_indices[-1]) + 1 if len(d_indices) else entry_idx + 480

        tl_key = (row['date'], row['cycle_num'])
        tl = time_levels_cache_full.get(tl_key, {})

        # Get day FVGs for hierarchy
        day_ts_start = m1_full_arrs['ts_ns'][day_start_p2]
        day_ts_end   = m1_full_arrs['ts_ns'][min(day_end_p2 - 1, len(m1_full_arrs['ts_ns']) - 1)]
        d_fvgs_5m  = detect_fvgs_htf(arrs_5m_full, day_ts_start, day_ts_end)
        d_fvgs_15m = detect_fvgs_htf(arrs_15m_full, day_ts_start, day_ts_end)

        targets = compute_target_hierarchy(
            m1_full_arrs, entry_idx, direction, entry_price,
            tl, d_fvgs_5m, d_fvgs_15m, day_start_p2, day_end_p2)

        if targets:
            pend['target_price'] = targets[0][0]
            row['target_price']  = round(targets[0][0], 2)
            row['target_type']   = targets[0][1]
        else:
            # Fallback: use TMSO or 1R
            tmso = tl.get('tmso')
            if tmso and ((direction == 'LONG' and tmso > entry_price) or
                         (direction == 'SHORT' and tmso < entry_price)):
                pend['target_price'] = tmso
                row['target_price']  = round(tmso, 2)
                row['target_type']   = 'tmso_fallback'
            else:
                risk = abs(entry_price - pend['stop_price'])
                tp_fallback = entry_price + risk if direction == 'LONG' else entry_price - risk
                pend['target_price'] = tp_fallback
                row['target_price']  = round(tp_fallback, 2)
                row['target_type']   = '1r_fallback'

    # Collect all entry bar indices for next-Q3 runner exit logic
    entry_indices = []
    for pend in pending_p2:
        idx = int(np.searchsorted(m1_full_arrs['ts_ns'], pend['entry_ts_ns'], side='left'))
        entry_indices.append(idx)

    print(f"[P2] Resolving {len(pending_p2)} trades (structural) ...")
    results_p2 = resolve_outcomes_structural(m1_full_arrs, pending_p2, entry_indices)

    for i, (outcome, net_r, mae_pct, mfe_pct, tp1_hit, runner_exit_r) in enumerate(results_p2):
        row_idx = pending_p2[i]['row_idx']
        row = all_rows_p2[row_idx]
        row['outcome']       = outcome
        row['r']             = net_r
        row['mae_pct']       = mae_pct
        row['mfe_pct']       = mfe_pct
        row['tp1_hit']       = tp1_hit
        row['runner_exit_r'] = runner_exit_r
        hr_rng = pending_p2[i]['hour_range_pts']
        entry_p = row['entry_price']
        if hr_rng > 0 and entry_p > 0:
            row['mae_pct_hr'] = round(mae_pct / 100.0 * entry_p / hr_rng * 100, 4)
            row['mfe_pct_hr'] = round(mfe_pct / 100.0 * entry_p / hr_rng * 100, 4)

    print("[P2] Building statistics ...")
    df_p2 = pd.DataFrame(all_rows_p2)
    stats_p2 = build_model_stats(df_p2, trading_days, args.table)

    # ══════════════════════════════════════════════════════════════════════════
    #  Package both profiles into JSON
    # ══════════════════════════════════════════════════════════════════════════
    output = {
        'Q3_INVERSE': {
            'profiles': {
                'q3_8bps': stats_p1,
                'structural_lon_ny': stats_p2,
            }
        }
    }

    out_path = Path(args.output)
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n[done] Results written to {out_path}")

    # Summary for both profiles
    for pk, stats in [('q3_8bps', stats_p1), ('structural_lon_ny', stats_p2)]:
        meta = stats.get('meta', {})
        rs   = stats.get('risk_stats', {})
        print(f"\n{'='*60}")
        print(f"  {pk}")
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
