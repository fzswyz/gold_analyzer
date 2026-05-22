"""
Skill 11: CFTC持仓分析

数据源: CFTC COT 周度报告，COMEX 黄金非商业净多头手数
更新频率: 每周五美国时间发布，通常延迟1周
评分逻辑:
    分位 + 变化量级 双维度打分，大幅增仓 > 小幅增仓
    极高分位(>85%)给予适当折扣（历史极值往往是阶段性顶部）
"""

from data_adapter import DataAdapter
from data_types import SkillResult, Signal
from skills.flow import _signal_from_score


def get_cot_analysis(adapter: DataAdapter) -> SkillResult:
    df = adapter.get_cot_data(weeks=52)

    # 空数据保护
    if df is None or len(df) < 2:
        return SkillResult(
            skill_id="cot", skill_name="CFTC持仓", agent_id="flow",
            signal=Signal.UNAVAILABLE, score=5.0, data={},
            summary="CFTC持仓数据暂不可用", available=False,
        )

    net_long   = int(df["net_long"].iloc[-1])
    net_change = int(df["net_long"].iloc[-1] - df["net_long"].iloc[-2])
    last_date  = str(df["date"].iloc[-1])[:10]

    # 1年分位
    pctl = round((df["net_long"] < net_long).mean() * 100, 1)

    # 变化量级：用历史周度变化的标准差分级
    weekly_changes = df["net_long"].diff().dropna().abs()
    change_std = weekly_changes.std() if len(weekly_changes) > 4 else 5000
    change_large = abs(net_change) > change_std        # 大幅变化
    change_dir   = "增" if net_change > 0 else "减"

    # 4周趋势
    if len(df) >= 5:
        trend_val = df["net_long"].iloc[-4:].values
        if trend_val[-1] > trend_val[0] * 1.05:
            trend_4w = "持续增仓"
        elif trend_val[-1] < trend_val[0] * 0.95:
            trend_4w = "持续减仓"
        else:
            trend_4w = "横盘震荡"
    else:
        trend_4w = "数据不足"

    # 评分：分位为主维度，变化量级为调节
    if pctl > 85:
        # 极高分位：机构高度拥挤，往往是阶段性顶部，适当折扣
        base_score = 6.0 if net_change > 0 else 5.0
    elif pctl > 70:
        base_score = 7.5 if net_change > 0 else 6.0
    elif pctl < 15:
        # 极低分位：机构极度悲观，有时是反转信号
        base_score = 3.0 if net_change < 0 else 4.0
    elif pctl < 30:
        base_score = 2.5 if net_change < 0 else 4.0
    else:
        base_score = 5.0

    # 变化量级调节 ±0.5
    if change_large and net_change > 0:
        base_score = min(9.0, base_score + 0.5)
    elif change_large and net_change < 0:
        base_score = max(1.0, base_score - 0.5)

    score = round(base_score, 1)

    # 极端分位提示
    if pctl > 85:
        extreme_note = "，分位极高需警惕拥挤交易"
    elif pctl < 15:
        extreme_note = "，分位极低或为阶段性底部"
    else:
        extreme_note = ""

    return SkillResult(
        skill_id="cot",
        skill_name="CFTC持仓",
        agent_id="flow",
        signal=_signal_from_score(score),
        score=score,
        data={
            "net_long":              net_long,
            "net_long_1w_change":    net_change,
            "net_long_percentile_1y": pctl,
            "change_magnitude":      "大幅" if change_large else "小幅",
            "trend_4w":              trend_4w,
            "last_report_date":      last_date,
            "data_as_of":            last_date,
        },
        summary=(
            f"COMEX黄金非商业净多头{net_long:,}手"
            f"（周{change_dir}{abs(net_change):,}手，{'大幅' if change_large else '小幅'}变化）"
            f"，近1年{pctl}%分位，4周趋势{trend_4w}{extreme_note}"
        ),
        available=True,
    )