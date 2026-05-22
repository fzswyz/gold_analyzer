"""
Skill 10: 市场风险情绪 — VIX水平 + 1年分位 + 周度变化。

VIX-黄金关系（非线性）:
    低VIX(<15)    → 市场乐观，避险溢价低，对黄金偏空
    正常VIX(15-20)→ 中性
    温和恐慌(20-30)→ 避险需求上升，利多黄金
    高恐慌(30-40) → 强避险需求，但开始出现流动性风险
    极端恐慌(>40) → 强制平仓阶段，黄金可能短期被连带砸，分数回落
                    历史案例：2008年10月、2020年3月

评分逻辑:
    层1 - VIX绝对水平（7段非线性映射）
    层2 - 1年分位调节（±0.5）：同样的VIX在不同市场环境意义不同
    层3 - 周度变化调节（±0.5）：突发飙升 vs 持续高位
"""

from data_adapter import DataAdapter
from data_types import SkillResult, Signal
from skills.macro import _signal_from_score


def get_risk_sentiment(adapter: DataAdapter) -> SkillResult:
    s = adapter.get_macro_series("vix", years=3)

    # 空数据保护
    if s is None or len(s) == 0:
        return SkillResult(
            skill_id="risk_sentiment", skill_name="市场风险情绪",
            agent_id="macro", signal=Signal.UNAVAILABLE, score=5.0,
            data={}, summary="VIX数据暂不可用", available=False,
        )

    current    = round(float(s.iloc[-1]), 1)
    data_as_of = s.index[-1].strftime("%Y-%m-%d") if hasattr(s.index[-1], "strftime") \
        else str(s.index[-1])[:10]

    # 近1周变化
    change_1w = round(
        current - float(s.iloc[-5]), 1
    ) if len(s) >= 5 else 0.0

    # 1年历史分位
    hist_1y = s.iloc[-252:] if len(s) >= 252 else s
    pctl    = round(float((hist_1y < current).mean() * 100), 1)

    # ── 层1：VIX绝对水平（7段非线性）────────────────────────────
    if current < 12:
        regime, base_score = "极度乐观", 3.0
    elif current < 15:
        regime, base_score = "低恐慌",   4.0
    elif current < 20:
        regime, base_score = "正常",     5.0
    elif current < 25:
        regime, base_score = "温和恐慌", 6.0
    elif current < 30:
        regime, base_score = "明显恐慌", 7.0
    elif current < 40:
        regime, base_score = "高恐慌",   7.5   # 避险需求强，但开始出现流动性风险
    else:
        regime, base_score = "极端恐慌", 6.0   # 强制平仓阶段，黄金可能短暂被砸

    # ── 层2：1年分位调节（±0.5）────────────────────────────────
    # 同样VIX=22，在历史低波动期是高位（更有信号意义），高波动期是正常值
    if pctl > 75:
        pctl_adj = +0.5
    elif pctl < 25:
        pctl_adj = -0.5
    else:
        pctl_adj = 0.0

    # ── 层3：周度变化调节（±0.5）────────────────────────────────
    # 突发飙升：即时避险需求冲击，信号更强
    # 持续高位（变化小）：市场已定价，边际影响减弱
    if change_1w >= 5:
        spike_adj = +0.5    # 突发飙升，即时避险冲击
    elif change_1w <= -5:
        spike_adj = -0.5    # 快速回落，恐慌消退
    else:
        spike_adj = 0.0

    # ── 综合评分 ─────────────────────────────────────────────────
    score = round(max(1.0, min(9.0, base_score + pctl_adj + spike_adj)), 1)

    # ── 描述 ─────────────────────────────────────────────────────
    if current >= 40:
        effect = "极端恐慌，避险需求极强，但警惕强制平仓导致黄金短期被连带砸盘（参考2008年10月、2020年3月）"
    elif current >= 25:
        effect = "恐慌情绪明显，避险需求上升，黄金短期受益"
    elif current >= 20:
        effect = "市场有所警惕，黄金小幅受益于避险需求"
    elif current >= 15:
        effect = "市场情绪平稳，黄金避险溢价不显著"
    else:
        effect = "市场极度乐观，黄金避险溢价极低"

    spike_note = ""
    if change_1w >= 5:
        spike_note = f"，本周骤升{change_1w}点（即时冲击）"
    elif change_1w <= -5:
        spike_note = f"，本周回落{abs(change_1w)}点（恐慌消退）"

    return SkillResult(
        skill_id="risk_sentiment",
        skill_name="市场风险情绪",
        agent_id="macro",
        signal=_signal_from_score(score),
        score=score,
        data={
            "vix_current":        current,
            "vix_1w_change":      change_1w,
            "vix_percentile_1y":  pctl,
            "risk_regime":        regime,
            "pctl_adj":           pctl_adj,
            "spike_adj":          spike_adj,
            "data_as_of":         data_as_of,
        },
        summary=f"VIX {current}（1年{pctl}%分位，{regime}）{spike_note}，{effect}",
        available=True,
    )