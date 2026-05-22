"""
Skill 13: SGE现货溢价 — 上海金现货 vs 期货升贴水，反映国内实物需求强度。

数据含义:
    premium = futures - spot
    > 0：期货升水（正常，市场预期价格上涨）
    < 0：期货贴水/现货升水（即时需求极强，现货供应偏紧）

评分逻辑（5档）:
    高升水 → 看多（市场强烈预期上涨）
    贴水  → 偏空（当期需求虽强但期货不买账，或供给过剩）
    平水附近 → 中性
"""

from data_adapter import DataAdapter
from data_types import SkillResult, Signal
from skills.flow import _signal_from_score
from config import DATA_SOURCE


def get_sge_premium(adapter: DataAdapter) -> SkillResult:
    if DATA_SOURCE == "free":
        return SkillResult(
            skill_id="sge_premium", skill_name="SGE现货溢价",
            agent_id="flow", signal=Signal.UNAVAILABLE, score=5.0,
            data={}, summary="SGE现货溢价不可用（free方案不支持SGE数据）",
            available=False,
        )

    # 数据获取保护
    try:
        spot    = adapter.get_sge_spot()
        futures = adapter.get_shfe_futures()
    except Exception as e:
        return SkillResult(
            skill_id="sge_premium", skill_name="SGE现货溢价",
            agent_id="flow", signal=Signal.UNAVAILABLE, score=5.0,
            data={}, summary=f"SGE数据获取失败：{e}", available=False,
        )

    # 除零保护
    if spot is None or spot <= 0:
        return SkillResult(
            skill_id="sge_premium", skill_name="SGE现货溢价",
            agent_id="flow", signal=Signal.UNAVAILABLE, score=5.0,
            data={}, summary="SGE现货价格数据异常", available=False,
        )

    premium     = round(float(futures) - float(spot), 2)
    premium_pct = round(premium / float(spot) * 100, 3)

    # data_as_of：现货/期货实时数据取当日
    from datetime import date
    data_as_of = date.today().strftime("%Y-%m-%d")

    # ── 5档评分 ──────────────────────────────────────────────────
    if premium_pct > 1.5:
        score = 8.5
        demand_desc = "期货强势升水，市场强烈预期价格上涨"
    elif premium_pct > 0.8:
        score = 7.0
        demand_desc = "期货明显升水，国内看涨情绪偏强"
    elif premium_pct > 0.2:
        score = 5.5
        demand_desc = "期货小幅升水，接近正常水平"
    elif premium_pct >= 0:
        score = 5.0
        demand_desc = "期货平水，市场情绪中性"
    elif premium_pct >= -0.5:
        score = 3.5
        demand_desc = "期货小幅贴水，现货即时需求偏强但期货不认可"
    else:
        score = 2.0
        demand_desc = "期货明显贴水，市场对后市偏悲观或现货供给充裕"

    premium_type = "升水" if premium >= 0 else "贴水"

    return SkillResult(
        skill_id="sge_premium",
        skill_name="SGE现货溢价",
        agent_id="flow",
        signal=_signal_from_score(score),
        score=score,
        data={
            "sge_spot":      round(float(spot), 2),
            "shfe_futures":  round(float(futures), 2),
            "premium_yuan":  premium,
            "premium_pct":   premium_pct,
            "premium_type":  premium_type,
            "data_as_of":    data_as_of,
        },
        summary=(
            f"SGE现货{spot:.2f}元/克，期货{premium_type}{abs(premium):.2f}元"
            f"（{premium_pct:+.3f}%），{demand_desc}"
        ),
        available=True,
    )