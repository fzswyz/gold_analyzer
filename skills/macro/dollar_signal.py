"""
Skill 8: 美元指数 — DXY走势 + 与黄金日收益率滚动相关性。

评分逻辑（两层）:
    层1 - 近1月涨跌幅（7档）：美元越弱 → score越高
    层2 - 3年历史分位调节（±0.5）：DXY处于历史高位是结构性利空
注：相关性系数仅作参考信息，不参与评分
"""

import pandas as pd
from data_adapter import DataAdapter
from data_types import SkillResult, Signal
from skills.macro import _signal_from_score, _trend


def get_dollar_signal(adapter: DataAdapter) -> SkillResult:
    s = adapter.get_macro_series("dxy", years=3)

    # 空数据保护
    if s is None or len(s) == 0:
        return SkillResult(
            skill_id="dollar", skill_name="美元指数",
            agent_id="macro", signal=Signal.UNAVAILABLE, score=5.0,
            data={}, summary="美元指数数据暂不可用", available=False,
        )

    current    = round(float(s.iloc[-1]), 2)
    data_as_of = s.index[-1].strftime("%Y-%m-%d") if hasattr(s.index[-1], "strftime") \
        else str(s.index[-1])[:10]

    # 近1月涨跌幅
    change_1m = round(
        (current / float(s.iloc[-22]) - 1) * 100, 2
    ) if len(s) >= 22 else 0.0

    # DXY 3年历史分位
    dxy_pct = round(float((s < current).mean() * 100), 1)

    trend = _trend(s)

    # ── 层1：近1月涨跌幅（7档）────────────────────────────────────
    if change_1m < -2.5:
        base_score = 8.5
    elif change_1m < -1.5:
        base_score = 7.5
    elif change_1m < -0.5:
        base_score = 6.0
    elif change_1m <= 0.5:
        base_score = 5.0
    elif change_1m <= 1.5:
        base_score = 4.0
    elif change_1m <= 2.5:
        base_score = 3.0
    else:
        base_score = 1.5

    # ── 层2：历史分位调节 ─────────────────────────────────────────
    # DXY处于历史高位 → 对黄金结构性利空 → 小幅扣分
    if dxy_pct > 75:
        level_adj = -0.5
    elif dxy_pct < 25:
        level_adj = +0.5
    else:
        level_adj = 0.0

    score = round(max(1.0, min(9.0, base_score + level_adj)), 1)

    # ── 相关性：统一用日收益率 ─────────────────────────────────────
    corr = -0.72  # 默认估计值
    try:
        gold      = adapter.get_gold_daily(years=1)
        gold_ret  = gold["close"].pct_change().dropna()   # 直接用index，无需set_index
        dxy_ret   = s.pct_change().dropna()
        common    = gold_ret.index.intersection(dxy_ret.index)
        if len(common) >= 40:
            corr = round(float(gold_ret[common].corr(dxy_ret[common])), 2)
    except Exception:
        pass  # 相关性计算失败不影响主评分

    # ── 描述 ──────────────────────────────────────────────────────
    direction = "走弱" if change_1m < 0 else "走强"
    gold_impact = (
        "利多黄金" if score >= 6.5 else
        "小幅利多" if score >= 5.5 else
        "小幅利空" if score <= 4.5 else
        "利空黄金" if score <= 3.5 else
        "对黄金影响中性"
    )

    return SkillResult(
        skill_id="dollar",
        skill_name="美元指数",
        agent_id="macro",
        signal=_signal_from_score(score),
        score=score,
        data={
            "dxy_current":      current,
            "dxy_1m_change_pct": change_1m,
            "dxy_percentile_3y": dxy_pct,
            "gold_dxy_corr_3m": corr,
            "corr_note":        "基于日收益率" if corr != -0.72 else "数据不足，使用默认估计",
            "dxy_trend":        trend,
            "level_adj":        level_adj,
            "data_as_of":       data_as_of,
        },
        summary=(
            f"美元指数{current}（3年{dxy_pct}%分位）"
            f"，近月{direction}{abs(change_1m)}%"
            f"，{gold_impact}"
            f"；DXY-黄金收益率相关系数{corr}"
        ),
        available=True,
    )