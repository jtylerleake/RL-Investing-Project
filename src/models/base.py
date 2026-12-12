class BaseStrategy:
    """Base class for RL agents and benchmark trading strategies.

    :param strategy_name: technique name
    :param strategy_type: ``'Agent'`` or ``'Benchmark'``
    """

    def __init__(self, strategy_name: str, strategy_type: str) -> None:
        if strategy_type not in ('Agent', 'Benchmark'):
            raise ValueError(f"strategy_type must be 'Agent' or 'Benchmark', got {strategy_type!r}")
        self.strategy_type = strategy_type
        self.strategy_name = strategy_name

    def reset(self) -> None:
        """Clear per-stock state before evaluating the next stock (benchmarks
        that cache indicators override this)."""
