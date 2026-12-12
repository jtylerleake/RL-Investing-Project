"""Tabular price/indicator data: fetch from Yahoo Finance, cache as CSV, trim.

Each ticker is cached in ``dataset/<TICKER>_data.csv``. A run reuses the cache
when it covers the requested date range and features, fetches only the
missing date ranges when it doesn't, and fetches everything when there is no
cache file.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from src.pipeline.features import DERIVED, LOOKBACK, required_columns
from src.utils.logging import get_logger

REQUIRED_COLUMNS = ['Open', 'High', 'Low', 'Close', 'Volume']
PRICE_COLUMNS = ['Open', 'High', 'Low', 'Close']
DATA_DIR = "./dataset"
# tickers whose Yahoo symbol changed; data is stored under the original name
YAHOO_RENAMES = {'MMC': 'MRSH'}  # Marsh & McLennan


class DataPipeline:
    """Retrieve, validate, cache and trim the timeseries for an experiment."""

    def __init__(self, experiment_name: str, run_id: Optional[str] = None,
                 data_dir: str = DATA_DIR) -> None:
        self.experiment_name = experiment_name
        self.run_id = run_id
        self.logger = get_logger(experiment_name, run_id=run_id)
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Fetching
    # ------------------------------------------------------------------

    @staticmethod
    def yahoo_symbol(ticker: str) -> str:
        """Yahoo's symbol for a ticker: renamed tickers map to the current
        symbol (history included), share classes use '-' (BRK.B -> BRK-B)."""
        return YAHOO_RENAMES.get(ticker, ticker).replace('.', '-')

    def fetch_price_data(self, ticker: str, start_date: str, end_date: str,
                         interval: str) -> pd.DataFrame:
        """Fetch one ticker's OHLCV history from Yahoo Finance, adjusted for
        splits and dividends, so day-to-day price ratios are total returns
        (see ``total_return_adjust``). The index is plain trading dates named
        ``date``. Returns an empty frame (and logs why) on failure."""
        import yfinance as yf  # network-only dependency; imported lazily

        try:
            self.logger.info(f"Fetching {ticker} data [{start_date} - {end_date}]")
            raw = yf.Ticker(self.yahoo_symbol(ticker)).history(
                start=start_date, end=end_date, interval=interval, auto_adjust=False)
        except Exception as e:
            self.logger.error(f"Error fetching data for {ticker}: {e}")
            return pd.DataFrame()

        if raw.empty:
            self.logger.warning(f"No data found for {ticker}")
            return pd.DataFrame()

        data, fixed = self.total_return_adjust(raw)
        for day in fixed:
            self.logger.warning(f"{ticker}: ignored Yahoo's dividend on {day.date()}, a spin-off "
                                f"already recorded as a split (would double-count it)")
        data = data.drop(columns=[c for c in ("Dividends", "Stock Splits", "Capital Gains",
                                              "Adj Close") if c in data.columns])
        data.columns = data.columns.str.replace(' ', '')
        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index)
        # exchange-local timestamps (e.g. 00:00-04:00) -> plain dates, as cached
        if data.index.tz is not None:
            data.index = data.index.tz_localize(None)
        data.index = data.index.normalize()
        data.index.name = 'date'

        missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
        if missing:
            self.logger.error(f"Missing required columns for {ticker}: {missing}")
            return pd.DataFrame()

        self.logger.info(f"Fetched {len(data)} records for {ticker}")
        return data

    @staticmethod
    def total_return_adjust(raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[pd.Timestamp]]:
        """Total-return OHLC from Yahoo's ``auto_adjust=False`` history.

        Yahoo's OHLC there are already split-adjusted; ``Adj Close / Close``
        is the cumulative dividend factor. Scaling OHLC by it is exactly
        what ``auto_adjust=True`` does, except on one known Yahoo error: a
        spin-off recorded both as a fractional "split" and as a dividend on
        the same day (e.g. DHR/Fortive 2016, ABT/Hospira 2004). The split
        already absorbs the spin-off, so that day's dividend step is removed
        from the factor. Returns ``(adjusted frame, corrected days)``.
        """
        data = raw.copy()
        factor = (data['Adj Close'] / data['Close']).to_numpy(dtype=np.float64)
        splits = data.get('Stock Splits', pd.Series(0.0, index=data.index)).to_numpy()
        dividends = data.get('Dividends', pd.Series(0.0, index=data.index)).to_numpy()
        fractional_split = (splits > 0) & (np.abs(splits - np.round(splits)) > 1e-6)
        fixed = []
        for i in np.flatnonzero(fractional_split & (dividends > 0)):
            if i == 0:
                continue
            step = factor[i - 1] / factor[i]  # this day's dividend adjustment
            factor[:i] /= step                # undo it for every earlier row
            fixed.append(data.index[i])
        for column in PRICE_COLUMNS:
            data[column] = data[column] * factor
        return data, fixed

    def fetch_technical_data(self, data: pd.DataFrame, config: Dict) -> pd.DataFrame:
        """Add the technical indicators (SMA, RSI, OBV) listed in
        ``config['Features']``, then forward/back-fill NaNs."""
        from finta import TA

        if data.empty:
            return data
        missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
        if missing:
            self.logger.error(f"Missing required columns for technical indicators: {missing}")
            return data

        features = required_columns(config.get('Features', []), config.get('Target', 'Close'))
        df = data.copy()
        if 'SMA' in features:
            df['SMA'] = TA.SMA(df, period=config.get('SMA periods'), column='close')
        if 'RSI' in features:
            df['RSI'] = TA.RSI(df, period=config.get('RSI periods'), column='close')
        if 'OBV' in features:
            df['OBV'] = TA.OBV(df, column='close')
        return df.ffill().bfill()

    def _fetch_with_indicators(self, ticker: str, start: str, end: str,
                               config: Dict) -> pd.DataFrame:
        data = self.fetch_price_data(ticker, start, end, interval=config['Update frequency'])
        return self.fetch_technical_data(data, config) if not data.empty else data

    # ------------------------------------------------------------------
    # Cache
    # ------------------------------------------------------------------

    def _cache_path(self, ticker: str) -> str:
        return os.path.join(self.data_dir, f"{ticker}_data.csv")

    def save_data(self, data: pd.DataFrame, filename: str) -> None:
        """Write a ticker's frame to the data directory (atomically)."""
        filepath = os.path.join(self.data_dir, filename)
        tmp = filepath + ".tmp"
        data.to_csv(tmp, index=True)
        os.replace(tmp, filepath)
        self.logger.info(f"Data saved to {filepath}")

    def load_data(self, filename: str) -> pd.DataFrame:
        """Read a cached frame from the data directory; empty if absent."""
        filepath = os.path.join(self.data_dir, filename)
        if not os.path.exists(filepath):
            self.logger.error(f"File not found: {filepath}")
            return pd.DataFrame()
        return pd.read_csv(filepath, index_col=0, parse_dates=True)

    def check_data_gaps(self, ticker: str, required_start: str, required_end: str,
                        required_features: List[str]) -> Dict:
        """Compare the cached file against the required range and features.

        Returns ``{'data', 'missing_dates', 'missing_features'}``; ``data`` is
        None when there is no usable cache file.
        """
        path = self._cache_path(ticker)
        if not os.path.exists(path):
            return {'data': None, 'missing_dates': {}, 'missing_features': list(required_features)}
        try:
            existing = pd.read_csv(path, index_col=0, parse_dates=True)
        except Exception as e:
            self.logger.error(f"Error reading cached data for {ticker}: {e}")
            return {'data': None, 'missing_dates': {}, 'missing_features': list(required_features)}

        existing_start = existing.index.min().strftime('%Y-%m-%d')
        existing_end = existing.index.max().strftime('%Y-%m-%d')
        missing_dates = {}
        if pd.to_datetime(required_start) < pd.to_datetime(existing_start):
            missing_dates['start'] = required_start
            missing_dates['existing_start'] = existing_start
        if pd.to_datetime(required_end) > pd.to_datetime(existing_end):
            missing_dates['end'] = required_end
            missing_dates['existing_end'] = existing_end

        missing_features = [f for f in required_features if f not in existing.columns]
        return {'data': existing, 'missing_dates': missing_dates,
                'missing_features': missing_features}

    def fetch_incremental_data(self, config: Dict, ticker: str, missing_dates: Dict,
                               missing_features: List[str]) -> pd.DataFrame:
        """Fetch the date ranges before and/or after the cached range."""
        periods = []
        if 'start' in missing_dates:
            periods.append((missing_dates['start'], missing_dates['existing_start']))
        if 'end' in missing_dates:
            periods.append((missing_dates['existing_end'], missing_dates['end']))

        frames = []
        for start, end in periods:
            self.logger.info(f"Fetching incremental data for {ticker}: {start} to {end}")
            fetched = self._fetch_with_indicators(ticker, start, end, config)
            if fetched.empty:
                self.logger.warning(f"No price data fetched for {ticker} ({start} to {end})")
            else:
                frames.append(fetched)
        if not frames:
            return pd.DataFrame()

        new_data = pd.concat(frames)
        new_data = new_data[~new_data.index.duplicated(keep='last')].sort_index()
        if missing_features:
            new_data = self.fetch_technical_data(new_data, config)
        return new_data

    @staticmethod
    def merge_incremental_data(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
        """Concatenate, keep the newer row for duplicate dates, sort by date."""
        if existing.empty:
            return new
        if new.empty:
            return existing
        combined = pd.concat([existing, new])
        return combined[~combined.index.duplicated(keep='last')].sort_index()

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def exe_data_pipeline(self, config: Dict) -> Dict[str, pd.DataFrame]:
        """Return ``{ticker: frame}`` for the experiment, trimmed to its date
        range and the raw columns its features need. Each frame also keeps
        the ``Observation window - 1`` rows (plus ``LOOKBACK`` with derived
        features) before ``Start date`` so the first observation window ends
        on the start date. Tickers whose data can't be prepared are logged
        and left out."""
        start_date, end_date = config['Start date'], config['End date']
        required_features = required_columns(config.get('Features', []), config.get('Target', 'Close'))
        derived_lookback = LOOKBACK if any(f in DERIVED for f in config.get('Features', [])) else 0

        # fetch a buffer before the start date so indicators are warmed up
        indicator_periods = max(config.get('SMA periods') or 0, config.get('RSI periods') or 0)
        fetch_start = self.business_date_adjust(
            start_date, config.get('Observation window', 0) + indicator_periods + derived_lookback)

        # observation windows (and derived features) need this many rows before the first one
        warmup_rows = max(config.get('Observation window', 1) - 1, 0) + derived_lookback

        stock_data = {}
        for ticker in config['Tickers']:
            data = self._prepare_ticker(ticker, fetch_start, end_date, required_features, config)
            if data.empty:
                self.logger.error(f"Failed to prepare data for {ticker}")
                continue
            data = self.trim_dates(data, pd.to_datetime(fetch_start), pd.to_datetime(end_date))
            first = int(data.index.searchsorted(pd.Timestamp(start_date, tz=data.index.tz)))
            if first < warmup_rows:
                self.logger.warning(f"{ticker}: only {first} of {warmup_rows} warm-up rows before "
                                    f"{start_date}; its first observations start later")
            data = data.iloc[max(first - warmup_rows, 0):]
            if required_features:
                data = data.drop(columns=[c for c in data.columns if c not in required_features])
            stock_data[ticker] = data

        self.logger.info(f"Prepared data for {len(stock_data)}/{len(config['Tickers'])} tickers")
        return stock_data

    def _prepare_ticker(self, ticker: str, fetch_start: str, end_date: str,
                        required_features: List[str], config: Dict) -> pd.DataFrame:
        gaps = self.check_data_gaps(ticker, fetch_start, end_date, required_features)
        existing = gaps['data']

        if existing is None:
            self.logger.info(f"Fetching all data for {ticker} (no cache)")
            data = self._fetch_with_indicators(ticker, fetch_start, end_date, config)
            if data.empty:
                return data
            is_valid, issues = self.validate_data(data, config)
            if not is_valid:
                self.logger.warning(f"Data validation failed for {ticker}: {issues}")
                return pd.DataFrame()
            self.save_data(data, f"{ticker}_data.csv")
            return data

        if gaps['missing_dates'] or gaps['missing_features']:
            new_data = self.fetch_incremental_data(
                config, ticker, gaps['missing_dates'], gaps['missing_features'])
            data = self.merge_incremental_data(existing, new_data)
            self.save_data(data, f"{ticker}_data.csv")
            return data

        return existing

    def validate_data(self, data: pd.DataFrame, config: Dict) -> Tuple[bool, List[str]]:
        """Check for missing feature columns, infinities and negative prices."""
        if data.empty:
            return False, ["Data is empty"]

        issues = []
        features = required_columns(config.get('Features', []), config.get('Target', 'Close'))
        if features:
            missing = [c for c in features if c not in data.columns]
            if missing:
                issues.append(f"Missing required columns: {missing}")
            present = [c for c in features if c in data.columns]
            inf_counts = np.isinf(data[present]).sum()
            if inf_counts.sum() > 0:
                issues.append(f"Infinite values found: {inf_counts.to_dict()}")
        if all(c in data.columns for c in PRICE_COLUMNS) and (data[PRICE_COLUMNS] < 0).any().any():
            issues.append("Negative prices found")
        return not issues, issues

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def business_date_adjust(date: str, n_days: int) -> str:
        """Return ``date`` minus ``n_days`` US business days (federal holidays
        within the preceding year are skipped)."""
        current = pd.to_datetime(date)
        holidays = set(USFederalHolidayCalendar().holidays(
            current - pd.Timedelta(days=365), current).date)
        subtracted = 0
        while subtracted < n_days:
            current -= pd.Timedelta(days=1)
            if current.weekday() < 5 and current.date() not in holidays:
                subtracted += 1
        return current.strftime('%Y-%m-%d')

    @staticmethod
    def trim_dates(data: pd.DataFrame, start_date_dt: pd.Timestamp,
                   end_date_dt: pd.Timestamp) -> pd.DataFrame:
        """Keep rows with ``start <= date <= end``. A tz-naive index is
        localized to UTC (as before) so comparisons are unambiguous."""
        if data.empty:
            return data
        tz = data.index.tz
        if tz is None:
            data = data.copy()
            data.index = data.index.tz_localize('UTC')
            tz = 'UTC'
        start = start_date_dt.tz_localize(tz) if start_date_dt.tz is None else start_date_dt
        end = end_date_dt.tz_localize(tz) if end_date_dt.tz is None else end_date_dt
        return data.loc[(data.index >= start) & (data.index <= end)]
