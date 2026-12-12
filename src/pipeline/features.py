"""Observation features: raw columns of the cached data, or stationary
features derived from them.

Raw columns (``Open``, ``High``, ``Low``, ``Close``, ``Volume``, ``SMA``,
``RSI``, ``OBV``) are price/volume *levels*: they trend over the years, so a
scaler fit on a training period sees later periods outside its range.
Derived features are ratios and returns, which stay on the same scale over
time (stationary) and describe what a trader would look at:

=================  ==================================================
``Return``         ``log(Close_t / Close_{t-1})``, the daily return
``Return 5d``      ``log(Close_t / Close_{t-5})``, the weekly return
``Return 20d``     ``log(Close_t / Close_{t-20})``, the monthly return
``Close/SMA``      ``log(Close_t / mean(Close_{t-19..t}))``, distance
                   from the 20-day moving average
``Range``          ``log(High_t / Low_t)``, the day's range (volatility)
``Close/Open``     ``log(Close_t / Open_t)``, the intraday move
``RSI scaled``     ``RSI_t / 100``
``Volume/avg``     ``log((Volume_t + 1) / (mean(Volume_{t-19..t}) + 1))``,
                   volume relative to its 20-day average
``Return 60d``     ``log(Close_t / Close_{t-60})``, the quarterly return
``Return 120d``    ``log(Close_t / Close_{t-120})``, the half-year return
``Return 250d``    ``log(Close_t / Close_{t-250})``, the yearly return
``Return 12-1``    ``log(Close_{t-21} / Close_{t-250})``, the yearly
                   return skipping the last month (momentum)
``Close/52w high`` ``log(Close_t / max(Close_{t-251..t}))``, distance
                   below the 52-week high
=================  ==================================================

Every derived feature uses only rows up to ``t`` (trailing windows), so
nothing looks ahead. The first ``LOOKBACK`` rows of a frame are undefined
(NaN) and are dropped before observation windows are built. The long
features (``LONG_FEATURES``) look back up to 251 rows; the data pipeline
still adds only ``LOOKBACK`` warm-up rows, so with them the first usable
observation comes later (``build_ticker_dataset`` drops the NaN rows).
"""

from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

RAW_COLUMNS = ('Open', 'High', 'Low', 'Close', 'Volume', 'SMA', 'RSI', 'OBV')
LOOKBACK = 20  # rows a derived feature may look back (longest trailing window)


def _log_ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    return np.log(a / b)


DERIVED: Dict[str, Tuple[Tuple[str, ...], Callable[[pd.DataFrame], pd.Series]]] = {
    'Return': (('Close',), lambda d: _log_ratio(d['Close'], d['Close'].shift(1))),
    'Return 5d': (('Close',), lambda d: _log_ratio(d['Close'], d['Close'].shift(5))),
    'Return 20d': (('Close',), lambda d: _log_ratio(d['Close'], d['Close'].shift(20))),
    'Close/SMA': (('Close',), lambda d: _log_ratio(d['Close'], d['Close'].rolling(20).mean())),
    'Range': (('High', 'Low'), lambda d: _log_ratio(d['High'], d['Low'])),
    'Close/Open': (('Close', 'Open'), lambda d: _log_ratio(d['Close'], d['Open'])),
    'RSI scaled': (('RSI',), lambda d: d['RSI'] / 100.0),
    'Volume/avg': (('Volume',), lambda d: _log_ratio(d['Volume'] + 1.0,
                                                     d['Volume'].rolling(20).mean() + 1.0)),
    'Return 60d': (('Close',), lambda d: _log_ratio(d['Close'], d['Close'].shift(60))),
    'Return 120d': (('Close',), lambda d: _log_ratio(d['Close'], d['Close'].shift(120))),
    'Return 250d': (('Close',), lambda d: _log_ratio(d['Close'], d['Close'].shift(250))),
    'Return 12-1': (('Close',), lambda d: _log_ratio(d['Close'].shift(21), d['Close'].shift(250))),
    'Close/52w high': (('Close',), lambda d: _log_ratio(d['Close'], d['Close'].rolling(252).max())),
}
LONG_FEATURES = ('Return 60d', 'Return 120d', 'Return 250d', 'Return 12-1', 'Close/52w high')
KNOWN_FEATURES = RAW_COLUMNS + tuple(DERIVED)


def unknown_features(features: Sequence[str]) -> List[str]:
    return [f for f in features if f not in KNOWN_FEATURES]


def required_columns(features: Sequence[str], target: str) -> List[str]:
    """Raw columns needed to compute ``features`` and the price ``target``,
    in ``RAW_COLUMNS`` order."""
    needed = {target}
    for feature in features:
        needed.update(DERIVED[feature][0] if feature in DERIVED else (feature,))
    return [c for c in RAW_COLUMNS if c in needed]


def compute_features(df: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """``df``'s raw columns and derived features, in ``features`` order. The
    leading rows of derived features are NaN (undefined)."""
    columns = {}
    for feature in features:
        columns[feature] = DERIVED[feature][1](df) if feature in DERIVED else df[feature]
    return pd.DataFrame(columns, index=df.index)
