"""技术分析类 Skill（6个）。"""

from data_types import Signal


def _signal_from_score(score: float) -> Signal:
    if score >= 6:
        return Signal.BULLISH
    elif score <= 4:
        return Signal.BEARISH
    return Signal.NEUTRAL


from skills.price.price_percentile import calc_price_percentile
from skills.price.ma_structure import calc_ma_structure
from skills.price.momentum import calc_momentum
from skills.price.volatility import calc_volatility
from skills.price.candlestick import detect_candlestick_patterns
from skills.price.support_resistance import calc_support_resistance
