"""宏观因子类 Skill（4个）。"""

from data_types import Signal


def _signal_from_score(score: float) -> Signal:
    if score >= 6:
        return Signal.BULLISH
    elif score <= 4:
        return Signal.BEARISH
    return Signal.NEUTRAL


def _trend(series, window=20) -> str:
    """近 window 日线性回归斜率判断趋势。"""
    import numpy as np
    if len(series) < window:
        return "横盘"
    y = series.iloc[-window:].values
    x = np.arange(window)
    slope = np.polyfit(x, y, 1)[0]
    if slope > 0.02 * abs(np.mean(y)):
        return "上行"
    elif slope < -0.02 * abs(np.mean(y)):
        return "下行"
    return "横盘"


from skills.macro.real_rates import get_real_rates
from skills.macro.dollar_signal import get_dollar_signal
from skills.macro.fed_policy import get_fed_policy
from skills.macro.risk_sentiment import get_risk_sentiment
