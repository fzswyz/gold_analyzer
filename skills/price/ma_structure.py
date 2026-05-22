"""
Skill 2: 均线结构评分 — 多周期EMA排列 + 金叉/死叉检测。

评分逻辑:
    统计5条EMA（5/20/60/120/250）两两组合共10对的多头排列比例
    满足短线在长线上方的对数 / 总对数 * 10 → base_score
    近10日内金叉 +0.5，死叉 -0.5
    数据不足250日时排除EMA250相关的4对，共计算6对
"""

from data_adapter import DataAdapter
from data_types import SkillResult, Signal
from skills.price import _signal_from_score


def calc_ma_structure(adapter: DataAdapter) -> SkillResult:
    df = adapter.get_gold_daily(years=2)

    # 空数据保护
    if df is None or len(df) < 60:
        return SkillResult(
            skill_id="ma_structure", skill_name="均线结构评分",
            agent_id="technical", signal=Signal.UNAVAILABLE, score=5.0,
            data={}, summary="价格数据不足，无法计算均线结构", available=False,
        )

    closes = df["close"]
    data_as_of = str(df.index[-1])[:10] if hasattr(df.index[-1], 'strftime') else ""

    # 统一计算为 Series，避免重复运算
    e5   = closes.ewm(span=5,   adjust=False).mean()
    e20  = closes.ewm(span=20,  adjust=False).mean()
    e60  = closes.ewm(span=60,  adjust=False).mean()
    e120 = closes.ewm(span=120, adjust=False).mean()

    ema5   = float(e5.iloc[-1])
    ema20  = float(e20.iloc[-1])
    ema60  = float(e60.iloc[-1])
    ema120 = float(e120.iloc[-1])

    # EMA250：数据不足时排除，不用ema120代替
    has_250 = len(closes) >= 250
    if has_250:
        e250  = closes.ewm(span=250, adjust=False).mean()
        ema250 = float(e250.iloc[-1])
        ma_named = [
            ("EMA5", ema5), ("EMA20", ema20), ("EMA60", ema60),
            ("EMA120", ema120), ("EMA250", ema250),
        ]
    else:
        ema250 = None
        ma_named = [
            ("EMA5", ema5), ("EMA20", ema20),
            ("EMA60", ema60), ("EMA120", ema120),
        ]

    # 两两组合，短线在长线上方计为多头排列
    pairs = [
        (ma_named[i][1], ma_named[j][1])
        for i in range(len(ma_named))
        for j in range(i + 1, len(ma_named))
    ]
    total   = len(pairs)
    bullish = sum(1 for a, b in pairs if a > b)
    base_score = round(bullish / total * 10, 1) if total > 0 else 5.0

    # 金叉/死叉检测（近30日内，找最近一次交叉）
    golden_cross = False
    death_cross  = False
    days_since   = 0

    for i in range(1, min(30, len(closes) - 1)):
        prev_diff = float(e20.iloc[-i - 1]) - float(e60.iloc[-i - 1])
        curr_diff = float(e20.iloc[-i])     - float(e60.iloc[-i])
        if prev_diff <= 0 and curr_diff > 0:
            golden_cross = True
            days_since   = i
            break
        elif prev_diff >= 0 and curr_diff < 0:
            death_cross = True
            days_since  = i
            break

    # 近期金叉/死叉对score微调
    score = base_score
    if golden_cross and days_since <= 10:
        score = min(9.0, score + 0.5)
    elif death_cross and days_since <= 10:
        score = max(1.0, score - 0.5)
    score = round(score, 1)

    # 排列描述
    if base_score >= 8:
        structure_desc = "完整多头排列"
    elif base_score >= 6:
        structure_desc = "多头排列为主"
    elif base_score >= 4:
        structure_desc = "多空混合"
    elif base_score >= 2:
        structure_desc = "空头排列为主"
    else:
        structure_desc = "完整空头排列"

    cross_desc = ""
    if golden_cross:
        cross_desc = f"，EMA20/60金叉形成{days_since}日{'（信号新鲜）' if days_since <= 10 else ''}"
    elif death_cross:
        cross_desc = f"，EMA20/60死叉形成{days_since}日{'（信号新鲜）' if days_since <= 10 else ''}"

    data = {
        "ema5":            round(ema5, 2),
        "ema20":           round(ema20, 2),
        "ema60":           round(ema60, 2),
        "ema120":          round(ema120, 2),
        "alignment_score": round(bullish / total, 2) if total > 0 else 0.5,
        "bullish_pairs":   bullish,
        "total_pairs":     total,
        "golden_cross":    golden_cross,
        "death_cross":     death_cross,
        "days_since_cross": days_since,
        "data_as_of":      data_as_of,
    }
    if has_250:
        data["ema250"] = round(ema250, 2)

    return SkillResult(
        skill_id="ma_structure",
        skill_name="均线结构评分",
        agent_id="technical",
        signal=_signal_from_score(score),
        score=score,
        data=data,
        summary=f"均线{structure_desc}（{bullish}/{total}对多头）{cross_desc}",
        available=True,
    )