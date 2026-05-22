"""季节统计类 Skill（2个）。"""

from data_types import Signal


def _signal_from_score(score: float) -> Signal:
    if score >= 6:
        return Signal.BULLISH
    elif score <= 4:
        return Signal.BEARISH
    return Signal.NEUTRAL


from skills.season.seasonality import get_seasonality
from skills.season.event_stats import get_event_stats
