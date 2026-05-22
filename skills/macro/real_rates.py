"""
Skill 7: 实际利率 — 10年TIPS收益率 + 5年盈亏平衡通胀率。

评分逻辑（三层叠加）:
    层1 - 绝对水平（基础分）: 实际利率越低/越负 → 基础分越高
    层2 - 动量调节: 近1月下行 → +；上行 → -
    层3 - 通胀预期调节: breakeven上升 → +（实际利率被动下压，利多黄金）
"""

from data_adapter import DataAdapter
from data_types import SkillResult, Signal
from skills.macro import _signal_from_score, _trend


def get_real_rates(adapter: DataAdapter) -> SkillResult:
    s = adapter.get_macro_series("real_rate_10y", years=3)

    # 空数据保护
    if s is None or len(s) == 0:
        return SkillResult(
            skill_id="real_rates", skill_name="实际利率",
            agent_id="macro", signal=Signal.UNAVAILABLE, score=5.0,
            data={}, summary="实际利率数据暂不可用", available=False,
        )

    current    = round(float(s.iloc[-1]), 2)
    data_as_of = s.index[-1].strftime("%Y-%m-%d") if hasattr(s.index[-1], "strftime") \
        else str(s.index[-1])[:10]

    # 近1月变化（bp）
    change_bp = round((current - float(s.iloc[-22])) * 100, 1) if len(s) >= 22 else 0.0
    trend     = _trend(s)

    # ── 层1：绝对水平基础分 ───────────────────────────────────────
    if current < -0.5:
        level_score = 8.0     # 负实际利率：持有黄金机会成本极低，结构性利多
    elif current < 0.5:
        level_score = 6.5     # 接近零：偏利多
    elif current < 1.5:
        level_score = 5.0     # 温和正利率：中性
    elif current < 2.5:
        level_score = 3.5     # 较高正利率：偏利空
    else:
        level_score = 2.0     # 高实际利率：持有黄金机会成本高，结构性利空

    # ── 层2：动量调节（近1月bp变化）────────────────────────────────
    if change_bp < -30:
        momentum_adj = +1.5
    elif change_bp < -10:
        momentum_adj = +0.5
    elif change_bp <= 10:
        momentum_adj = 0.0
    elif change_bp <= 30:
        momentum_adj = -0.5
    else:
        momentum_adj = -1.5

    # ── 层3：通胀预期调节（breakeven_5y）────────────────────────────
    be = adapter.get_macro_series("breakeven_5y", years=3)
    if be is not None and len(be) >= 22:
        be_cur = round(float(be.iloc[-1]), 2)
        be_chg = round((float(be.iloc[-1]) - float(be.iloc[-22])) * 100, 1)
        # 通胀预期上升 → 实际利率被动压低 → 利多黄金
        if be_chg > 10:
            be_adj = +0.5
        elif be_chg < -10:
            be_adj = -0.5
        else:
            be_adj = 0.0
    elif be is not None and len(be) > 0:
        be_cur = round(float(be.iloc[-1]), 2)
        be_chg = 0.0
        be_adj = 0.0
    else:
        be_cur, be_chg, be_adj = 0.0, 0.0, 0.0

    # ── 综合评分 ──────────────────────────────────────────────────
    score = round(max(1.0, min(9.0, level_score + momentum_adj + be_adj)), 1)

    # ── 文字描述 ──────────────────────────────────────────────────
    level_desc = (
        "负实际利率（极度利多）" if current < -0.5 else
        "低实际利率（偏利多）"   if current < 0.5  else
        "温和正利率（中性）"     if current < 1.5  else
        "较高实际利率（偏利空）" if current < 2.5  else
        "高实际利率（极度利空）"
    )
    momentum_desc = (
        f"近月{'下行' if change_bp < 0 else '上行'}{abs(change_bp):.0f}bp"
        + ("，动量利多" if momentum_adj > 0 else "，动量利空" if momentum_adj < 0 else "，动量中性")
    )

    return SkillResult(
        skill_id="real_rates",
        skill_name="实际利率",
        agent_id="macro",
        signal=_signal_from_score(score),
        score=score,
        data={
            "real_rate_10y":         current,
            "real_rate_1m_change_bp": change_bp,
            "trend":                 trend,
            "level_score":           level_score,
            "momentum_adj":          momentum_adj,
            "breakeven_5y":          be_cur,
            "breakeven_1m_change_bp": be_chg,
            "breakeven_adj":         be_adj,
            "data_as_of":            data_as_of,
        },
        summary=(
            f"10年实际利率{current}%（{level_desc}）"
            f"，{momentum_desc}"
            + (f"，通胀预期{'上升' if be_chg > 0 else '下降'}{abs(be_chg):.0f}bp" if abs(be_chg) > 5 else "")
        ),
        available=True,
    )