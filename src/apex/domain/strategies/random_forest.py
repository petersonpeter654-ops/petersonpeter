"""A Random Forest classifier, replayed through this engine's execution model.

**This strategy is a measurement instrument, not a trading system.** It exists
to answer one question: does apex's own sizing, risk control and cost model
agree with the external harness that produced the model's out-of-sample
probabilities? Its research result — /home/peterson/rf_test/FINDINGS.md — is
that the edge survives only above p>0.70 and dies if the assumed spread is
understated by 15%. It is exported so that number can be checked here rather
than taken on faith, and it is listed in no engine's config.

**On the probability table.** Feature computation and model fitting happen
outside this process; what is loaded is a table of
``timestamp -> (p_up, atr)`` produced by a purged walk-forward, where every
probability came from a forest trained only on bars strictly before its own
fold and with the label-overlap window removed. Nothing in the table has seen
its own future. Reimplementing thirty-six features here instead would have
introduced a silent parity risk — a feature that differs in the fourth decimal
makes this a different strategy than the one measured, and nothing would say
so. The table is read once at construction; :meth:`evaluate` is a dictionary
lookup and stays pure.

**On the score.** Apex scores are a percentage of available evidence. Here the
only evidence is the model's confidence, so the score is
``|p - 0.5| * 200``: p=0.60 scores 20, p=0.70 scores 40, p=0.75 scores 50.
That makes ``--min-score`` the conviction threshold directly.

**On reward-to-risk.** Symmetric +/-1 ATR barriers, so RR is exactly 1.0 and
the live policy of 1.5 refuses every signal this produces. That is the correct
behaviour and is not worked around here; measuring the family requires
``--min-reward 1.0`` on the backtest, which the CLI already documents as a
measurement affordance rather than a trading one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from apex.domain.market import MarketView
from apex.domain.signal import Score, ScoreComponent, Signal, TakeProfit
from apex.domain.types import Direction, Timeframe
from apex.errors import DomainError, InsufficientDataError

__all__ = ["RandomForestSignals", "RandomForestParams"]

DEFAULT_TABLE = Path("/home/peterson/newpro/backtests/rf_predictions.json")


@dataclass(frozen=True, slots=True)
class RandomForestParams:
    """Configuration for :class:`RandomForestSignals`.

    Args:
        table: Path to the exported walk-forward probability table.
        entry_timeframe: Must match the timeframe the table was built on.
        min_edge: Smallest ``|p - 0.5|`` that produces a signal at all. This is
            a floor, not the conviction filter — ``--min-score`` is that, and
            keeping the floor low lets one run measure every threshold.
        stop_atr / target_atr: Barrier distances, in ATRs. Symmetric by
            construction: the model was trained on symmetric barriers and
            moving one without retraining measures a system nobody fitted.
    """

    table: Path = DEFAULT_TABLE
    entry_timeframe: Timeframe = Timeframe.H1
    min_edge: float = 0.05
    stop_atr: Decimal = Decimal("1.0")
    target_atr: Decimal = Decimal("1.0")


class RandomForestSignals:
    """Replays pre-computed out-of-sample model probabilities as signals."""

    name = "random_forest"

    def __init__(self, params: RandomForestParams | None = None) -> None:
        self.params = params or RandomForestParams()
        self._table: dict[str, dict[str, tuple[float, float]]] = {}
        path = Path(self.params.table)
        if not path.exists():
            raise DomainError(
                f"no probability table at {path}. Build it with "
                "`python3 export_preds.py` in /home/peterson/rf_test — this "
                "strategy cannot infer one and will not guess."
            )
        raw = json.loads(path.read_text())
        for symbol, rows in raw["pairs"].items():
            self._table[symbol] = {ts: (p, atr) for ts, p, atr in rows}
        self._horizon = int(raw.get("horizon", 24))

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe,)

    @property
    def warmup_bars(self) -> int:
        # The table already encodes every indicator the model used, so this
        # only needs enough bars for the view to be well-formed.
        return 50

    def coverage(self, symbol: str) -> int:
        """Predictions held for a symbol. Zero means this run measures nothing."""
        return len(self._table.get(symbol, {}))

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        try:
            bars = view.require(params.entry_timeframe, 2)
        except InsufficientDataError:
            return None

        rows = self._table.get(view.symbol)
        if not rows:
            return None

        bar = bars.last
        key = _key(bar.timestamp)
        found = rows.get(key)
        if found is None:
            return None            # outside the walk-forward's test windows
        prob, atr = found

        edge = prob - 0.5
        if abs(edge) < params.min_edge or atr <= 0:
            return None
        direction = Direction.LONG if edge > 0 else Direction.SHORT

        close = bar.close
        stop_distance = view.instrument.to_price(atr * float(params.stop_atr))
        target_distance = view.instrument.to_price(atr * float(params.target_atr))
        if stop_distance <= 0:
            return None
        stop = view.instrument.round_price(close - stop_distance * direction.sign)
        target = view.instrument.round_price(close + target_distance * direction.sign)
        if abs(close - stop) <= 0:
            return None

        score = Score(
            components=(
                ScoreComponent(
                    name="model_confidence",
                    points=min(abs(edge) * 200.0, 100.0),
                    max_points=100.0,
                    detail=f"p(up)={prob:.3f} from a purged walk-forward forest",
                ),
            )
        )
        return Signal(
            instrument=view.instrument,
            direction=direction,
            strategy=self.name,
            timeframe=params.entry_timeframe,
            created_at=view.as_of,
            entry=close,
            stop_loss=stop,
            score=score,
            take_profits=(TakeProfit(price=target, fraction=Decimal(1), label="1 ATR"),),
        )


def _key(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S")
