"""资金流向类 Skill（5个）。"""

from data_types import Signal


def _signal_from_score(score: float) -> Signal:
    if score >= 6:
        return Signal.BULLISH
    elif score <= 4:
        return Signal.BEARISH
    return Signal.NEUTRAL


from skills.flow.cot_analysis import get_cot_analysis
from skills.flow.etf_flows import get_etf_flows
from skills.flow.sge_premium import get_sge_premium
from skills.flow.gdx_strength import get_gdx_strength
from skills.flow.central_bank import get_central_bank
