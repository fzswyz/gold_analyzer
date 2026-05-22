"""Skill 9: 美联储政策 — 联邦基金利率水平 + 周期判定 + 政策方向。"""

from data_adapter import DataAdapter
from data_types import SkillResult
from skills.macro import _signal_from_score, _trend


def get_fed_policy(adapter: DataAdapter) -> SkillResult:
    s = adapter.get_macro_series("fed_funds_rate", years=3)
    current = round(float(s.iloc[-1]), 2)

    if len(s) >= 252:
        change_1y_bp = round((current - float(s.iloc[-252])) * 100, 1)
    else:
        change_1y_bp = 0.0

    if change_1y_bp < -50:
        cycle = "降息周期"
        score = 7.0
    elif change_1y_bp > 50:
        cycle = "加息周期"
        score = 3.0
    else:
        cycle = "暂停/平稳"
        score = 5.0

    trend = _trend(s, window=126)

    return SkillResult(
        skill_id="fed_policy",
        skill_name="美联储政策",
        agent_id="macro",
        signal=_signal_from_score(score),
        score=score,
        data={
            "current_rate": current, "rate_1y_change_bp": change_1y_bp,
            "rate_cycle": cycle, "rate_trend": trend,
        },
        summary=f"联邦基金利率{current}%，1年变化{change_1y_bp}bp，处于{cycle}，对黄金中长期偏{'利好' if score > 5.5 else '中性'}",
    )
