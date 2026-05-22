"""Skill 16: 月度季节性 — 近5年各月胜率 + 平均涨跌幅。"""

from datetime import datetime

import pandas as pd
from data_adapter import DataAdapter
from data_types import SkillResult
from skills.season import _signal_from_score


def get_seasonality(adapter: DataAdapter) -> SkillResult:
    df = adapter.get_gold_daily(years=5)
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year

    monthly = []
    for (y, m), group in df.groupby(["year", "month"]):
        if len(group) < 3:
            continue
        ret = (float(group["close"].iloc[-1]) / float(group["close"].iloc[0]) - 1) * 100
        monthly.append({"month": m, "return": ret})

    mr = pd.DataFrame(monthly)
    stats = {}
    for m in range(1, 13):
        md = mr[mr["month"] == m]
        if len(md) > 0:
            stats[m] = {
                "win_rate": round((md["return"] > 0).mean(), 2),
                "avg_return": round(md["return"].mean(), 1),
            }
        else:
            stats[m] = {"win_rate": 0.5, "avg_return": 0.0}

    cm = datetime.now().month
    names = ["1月", "2月", "3月", "4月", "5月", "6月", "7月", "8月", "9月", "10月", "11月", "12月"]
    wr = stats[cm]["win_rate"]
    ar = stats[cm]["avg_return"]

    if wr > 0.6:
        score = 6.5
    elif wr < 0.4:
        score = 3.5
    else:
        score = 5.0

    return SkillResult(
        skill_id="seasonality",
        skill_name="月度季节性",
        agent_id="season",
        signal=_signal_from_score(score),
        score=score,
        data={
            "current_month": cm, "current_month_name": names[cm - 1],
            "win_rate_5y": wr, "avg_return_5y": ar,
            "all_months_win_rate": [stats[m]["win_rate"] for m in range(1, 13)],
        },
        summary=f"{names[cm-1]}历史胜率{wr*100:.0f}%，平均涨幅{ar:+.1f}%"
                + ("（历史偏强月）" if wr > 0.6 else "（历史偏弱月）" if wr < 0.4 else ""),
    )
