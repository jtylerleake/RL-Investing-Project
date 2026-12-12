"""Rule-based benchmark strategies.

Every benchmark is stepped through a stock's environment by
``rollout_benchmark`` and called as ``predict(price_data, last_action, row)``:

* ``price_data``: the stock's full frame (all history up to the end date),
* ``last_action``: the previous action this episode (``None`` on the first step),
* ``row``: the position in ``price_data`` of the date the environment is on.

A strategy may use rows ``<= row`` only (what is known on that date). The
returned action is the position held from that date to the next one:
0 = cash, 1 = long. ``reset()`` is called before each stock.
"""

import random

import pandas as pd

from src.models.base import BaseStrategy


class MACD(BaseStrategy):
    """Moving Average Convergence Divergence crossover strategy: go long when
    the MACD line crosses above its signal line, go to cash when it crosses
    below, otherwise keep the last position.

    :param fast_period: short-term EMA period
    :param slow_period: long-term EMA period
    :param signal_period: signal line EMA period
    """

    def __init__(self, fast_period: int = 12, slow_period: int = 26,
                 signal_period: int = 9) -> None:
        super().__init__(strategy_name='MACD', strategy_type='Benchmark')
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        self.macd_data = None

    def reset(self) -> None:
        """Forget the cached indicator (the next stock gets its own)."""
        self.macd_data = None

    def predict(self, price_data: pd.DataFrame, last_action, row: int) -> int:
        last_action = 0 if last_action is None else last_action
        # the EMAs need this much history before crossovers mean anything
        if row < self.slow_period + self.signal_period or row >= len(price_data):
            return last_action

        # EMAs only look backwards, so computing them over the whole frame
        # once gives every row the value known on that date
        if self.macd_data is None:
            from finta import TA
            self.macd_data = TA.MACD(price_data, period_fast=self.fast_period,
                                     period_slow=self.slow_period, signal=self.signal_period)

        macd, signal = self.macd_data['MACD'].iloc[row], self.macd_data['SIGNAL'].iloc[row]
        prev_macd = self.macd_data['MACD'].iloc[row - 1]
        prev_signal = self.macd_data['SIGNAL'].iloc[row - 1]
        if pd.isna(macd) or pd.isna(signal) or pd.isna(prev_macd) or pd.isna(prev_signal):
            return last_action

        if prev_macd <= prev_signal and macd > signal:
            return 1
        if prev_macd >= prev_signal and macd < signal:
            return 0
        return last_action


class SignR(BaseStrategy):
    """Sign of returns: long after an up day, cash after a down day."""

    def __init__(self) -> None:
        super().__init__(strategy_name='Sign(R)', strategy_type='Benchmark')

    def predict(self, price_data: pd.DataFrame, last_action, row: int) -> int:
        last_action = 0 if last_action is None else last_action
        if row < 1 or row >= len(price_data):
            return last_action
        current_price = price_data['Close'].iloc[row]
        prev_price = price_data['Close'].iloc[row - 1]
        if pd.isna(current_price) or pd.isna(prev_price):
            return last_action
        if current_price > prev_price:
            return 1
        if current_price < prev_price:
            return 0
        return last_action


class Long(BaseStrategy):
    """Buy and hold: long on every step."""

    def __init__(self) -> None:
        super().__init__(strategy_name='Long', strategy_type='Benchmark')

    def predict(self, price_data, last_action, row) -> int:
        return 1


class Random(BaseStrategy):
    """Uniformly random position on every step, from its own generator
    (seeded by ``seed``) so it is reproducible whatever else draws numbers."""

    def __init__(self, seed=None) -> None:
        super().__init__(strategy_name='Random', strategy_type='Benchmark')
        self.rng = random.Random(seed)

    def predict(self, price_data: pd.DataFrame, last_action, row: int) -> int:
        return self.rng.choice([0, 1])
