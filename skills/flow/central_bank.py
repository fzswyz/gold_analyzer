"""Skill 15: 央行购金 — 全球央行季度净购金量 + 趋势判定。"""

from data_adapter import DataAdapter
from data_types import SkillResult, Signal
from skills.flow import _signal_from_score


def get_central_bank(adapter: DataAdapter) -> SkillResult:
    df = adapter.get_central_bank_purchases()

    # 空数据保护
    if df is None or len(df) == 0:
        return SkillResult(
            skill_id="central_bank", skill_name="央行购金", agent_id="flow",
            signal=Signal.UNAVAILABLE, score=5.0, data={},
            summary="央行购金数据暂不可用", available=False,
        )

    df = df.dropna(subset=["net_tons"])
    if len(df) == 0:
        return SkillResult(
            skill_id="central_bank", skill_name="央行购金", agent_id="flow",
            signal=Signal.UNAVAILABLE, score=5.0, data={},
            summary="央行购金数据无效", available=False,
        )

    latest  = float(df["net_tons"].iloc[-1])
    quarter = str(df["quarter"].iloc[-1])

    # 近4季均值（注意是4不是5）
    avg_4q   = round(float(df["net_tons"].iloc[-4:].mean()), 1) if len(df) >= 4 else latest
    # 历史基准从数据本身算，而不是硬编码
    hist_avg = round(float(df["net_tons"].mean()), 1) if len(df) >= 4 else latest

    # 趋势：取近3季方向
    if len(df) >= 3:
        v = df["net_tons"].iloc[-3:].values
        if v[-1] > v[-3] * 1.15:
            trend = "持续增长"
        elif v[-1] > v[-3] * 1.0:
            trend = "温和增长"
        elif v[-1] < v[-3] * 0.85:
            trend = "明显放缓"
        elif v[-1] < v[-3] * 1.0:
            trend = "小幅放缓"
        else:
            trend = "基本稳定"
    else:
        trend = "数据不足"

    # 5档评分（含净卖出负值场景）
    if latest < 0:
        score = 1.5                        # 央行净卖出，极度看空
    elif latest > hist_avg * 1.3:
        score = 8.0                        # 强劲购金
    elif latest > hist_avg * 1.0:
        score = 6.5                        # 高于历史均值
    elif latest > hist_avg * 0.7:
        score = 5.0                        # 接近历史均值
    elif latest > hist_avg * 0.5:
        score = 3.5                        # 明显低于均值
    else:
        score = 2.0                        # 极低购金量

    # 趋势微调 ±0.5
    if "持续增长" in trend:
        score = min(9.0, score + 0.5)
    elif "明显放缓" in trend:
        score = max(1.0, score - 0.5)

    score = round(score, 1)

    # 生成summary
    if latest < 0:
        desc = f"，央行转为净卖出，信号极度看空"
    elif score >= 7.0:
        desc = f"，央行购金维持高位，中长期支撑强"
    elif score >= 5.5:
        desc = f"，购金力度高于历史均值，信号偏多"
    elif score >= 4.5:
        desc = f"，购金力度接近历史均值，信号中性"
    else:
        desc = f"，购金力度低于历史均值，支撑减弱"

    return SkillResult(
        skill_id="central_bank",
        skill_name="央行购金",
        agent_id="flow",
        signal=_signal_from_score(score),
        score=score,
        data={
            "latest_quarter":  quarter,
            "latest_net_tons": latest,
            "avg_4q_tons":     avg_4q,
            "hist_avg_tons":   hist_avg,
            "trend":           trend,
            "data_as_of":      quarter,   # 数据新鲜度字段
        },
        summary=f"{quarter}全球央行净购金{latest:.0f}吨"
                f"，近4季均值{avg_4q:.0f}吨，趋势{trend}{desc}",
        available=True,
    )