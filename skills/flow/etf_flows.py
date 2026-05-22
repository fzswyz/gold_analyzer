"""
Skill 12: ETF资金流 — GLD/黄金ETF规模变化

评分逻辑:
    近1月变化为主维度（5档），近1周方向为动量调节（±0.5）
    近1月与近1周方向相反时扣分（动量衰减信号）
"""

from data_adapter import DataAdapter
from data_types import SkillResult, Signal
from skills.flow import _signal_from_score


def get_etf_flows(adapter: DataAdapter) -> SkillResult:
    df = adapter.get_etf_aum()

    if df is None or len(df) < 2:
        return SkillResult(
            skill_id="etf_flows", skill_name="ETF资金流", agent_id="flow",
            signal=Signal.UNAVAILABLE, score=5.0, data={},
            summary="ETF资金流数据暂不可用", available=False,
        )

    df = df.dropna(subset=["aum_billion"])
    aum = round(float(df["aum_billion"].iloc[-1]), 1)

    # 近1月变化（约21个交易日）
    chg_1m = round(
        (df["aum_billion"].iloc[-1] / df["aum_billion"].iloc[-22] - 1) * 100, 1
    ) if len(df) >= 22 else 0.0

    # 近1周变化（5个交易日）
    chg_1w = round(
        (df["aum_billion"].iloc[-1] / df["aum_billion"].iloc[-6] - 1) * 100, 1
    ) if len(df) >= 6 else 0.0

    # 流向描述（与score阈值统一用±1%）
    if chg_1m > 1:
        direction = "净流入"
    elif chg_1m < -1:
        direction = "净流出"
    else:
        direction = "小幅波动"

    # 5档基础评分
    if chg_1m > 5:
        score = 8.5
    elif chg_1m > 3:
        score = 7.5
    elif chg_1m > 1:
        score = 6.5
    elif chg_1m > -1:
        score = 5.0
    elif chg_1m > -3:
        score = 3.5
    elif chg_1m > -5:
        score = 2.5
    else:
        score = 1.5

    # 近1周动量调节
    # 同向强化：1周也在净流入/流出，趋势延续
    if chg_1w > 0.5 and chg_1m > 0:
        score = min(9.0, score + 0.5)
    elif chg_1w < -0.5 and chg_1m < 0:
        score = max(1.0, score - 0.5)
    # 反向衰减：1周与1月方向相反，动量减弱
    elif chg_1w < -0.5 and chg_1m > 1:
        score = max(1.0, score - 0.5)
    elif chg_1w > 0.5 and chg_1m < -1:
        score = min(9.0, score + 0.5)

    score = round(score, 1)

    # data_as_of 取df最后一行的日期
    last_date = str(df.index[-1])[:10] if hasattr(df.index, 'strftime') else str(df["date"].iloc[-1])[:10] if "date" in df.columns else "N/A"

    return SkillResult(
        skill_id="etf_flows",
        skill_name="ETF资金流",
        agent_id="flow",
        signal=_signal_from_score(score),
        score=score,
        data={
            "aum_billion":       aum,
            "aum_1w_change_pct": chg_1w,
            "aum_1m_change_pct": chg_1m,
            "flow_direction":    direction,
            "data_as_of":        last_date,
        },
        summary=(
            f"黄金ETF规模{aum}B，近月{'+' if chg_1m >= 0 else ''}{chg_1m}%"
            f"（{direction}），近周{'+' if chg_1w >= 0 else ''}{chg_1w}%"
            + ("，资金持续流入信号偏强" if score >= 7 else
               "，资金持续流出信号偏弱" if score <= 3 else
               "，动量出现反转迹象" if (chg_1w * chg_1m < 0) else "")
        ),
        available=True,
    )