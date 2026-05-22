"""
Skill 5: K线形态 — 近10日检测吞没/十字星/锤子线/射击之星/三连阳/三连阴。

形态权重:
    D-1 至 D-3（近3日）: 权重 2.0
    D-4 至 D-10（较早）: 权重 1.0
score = 5.0 + Σ(多头形态权重) - Σ(空头形态权重)，裁剪至[1, 9]
"""

from data_adapter import DataAdapter
from data_types import SkillResult, Signal
from skills.price import _signal_from_score


def detect_candlestick_patterns(adapter: DataAdapter) -> SkillResult:
    df = adapter.get_gold_daily(years=1)

    # 空数据保护
    if df is None or len(df) < 10:
        return SkillResult(
            skill_id="candlestick", skill_name="K线形态",
            agent_id="technical", signal=Signal.NEUTRAL, score=5.0,
            data={"patterns_detected": [], "pattern_labels": [],
                  "bull_count": 0, "bear_count": 0},
            summary="数据不足，无法检测K线形态", available=False,
        )

    recent = df.iloc[-10:].reset_index(drop=True)
    data_as_of = df.index[-1].strftime("%Y-%m-%d") if hasattr(df.index[-1], "strftime") \
        else str(df.index[-1])[:10]

    patterns, labels = [], []
    bull_count, bear_count = 0, 0
    score_adj = 0.0  # 加权得分调整量

    for i in range(1, len(recent)):
        curr = recent.iloc[i]
        prev = recent.iloc[i - 1]

        body        = abs(curr["close"] - curr["open"])
        total_range = curr["high"] - curr["low"]
        lower_shadow = min(curr["open"], curr["close"]) - curr["low"]
        upper_shadow = curr["high"] - max(curr["open"], curr["close"])

        # 越近权重越高：D-1~D-3 权重2.0，其余1.0
        days_ago = len(recent) - 1 - i   # 0=今日, 1=昨日, ...
        weight   = 2.0 if days_ago <= 2 else 1.0
        label_tag = f"D-{days_ago}" if days_ago > 0 else "今日"

        detected = False

        # 多头吞没
        if (curr["close"] > curr["open"]
                and prev["close"] < prev["open"]
                and curr["close"] > prev["open"]
                and curr["open"] < prev["close"]):
            patterns.append("bullish_engulfing")
            labels.append(f"多头吞没({label_tag})")
            bull_count += 1
            score_adj  += weight
            detected    = True

        # 空头吞没
        elif (curr["close"] < curr["open"]
              and prev["close"] > prev["open"]
              and curr["close"] < prev["open"]
              and curr["open"] > prev["close"]):
            patterns.append("bearish_engulfing")
            labels.append(f"空头吞没({label_tag})")
            bear_count += 1
            score_adj  -= weight
            detected    = True

        # 十字星（实体 < 全幅10%）→ 中性，不计入多空计数
        if not detected and total_range > 0 and body < total_range * 0.1:
            patterns.append("doji")
            labels.append(f"十字星({label_tag})")
            continue   # 十字星不再检测锤子线/射击之星

        # 锤子线（下影线 > 2x实体，上影线 < 0.3x实体）
        if body > 0 and lower_shadow > body * 2 and upper_shadow < body * 0.3:
            patterns.append("hammer")
            labels.append(f"锤子线({label_tag})")
            bull_count += 1
            score_adj  += weight

        # 射击之星（上影线 > 2x实体，下影线 < 0.3x实体）
        if body > 0 and upper_shadow > body * 2 and lower_shadow < body * 0.3:
            patterns.append("shooting_star")
            labels.append(f"射击之星({label_tag})")
            bear_count += 1
            score_adj  -= weight

    # 三连阳 / 三连阴（最近3根K线）
    last3 = recent.iloc[-3:]
    if (all(last3["close"] > last3["open"])
            and all(last3["close"].diff().iloc[1:] > 0)):
        patterns.append("three_white_soldiers")
        labels.append("三连阳")
        bull_count += 1
        score_adj  += 2.0   # 三连阳固定用高权重

    if (all(last3["close"] < last3["open"])
            and all(last3["close"].diff().iloc[1:] < 0)):
        patterns.append("three_black_crows")
        labels.append("三连阴")
        bear_count += 1
        score_adj  -= 2.0

    score = round(max(1.0, min(9.0, 5.0 + score_adj)), 1)

    # 无形态时的摘要
    if not patterns:
        summary = "近10日未检测到明显K线形态"
    else:
        recent_labels = [l for l in labels if "D-1" in l or "D-2" in l or "今日" in l]
        recent_note   = f"，近期信号：{'、'.join(recent_labels)}" if recent_labels else ""
        summary = (
            f"近10日检测到{len(patterns)}个形态"
            f"（多头{bull_count}个，空头{bear_count}个）{recent_note}"
        )

    return SkillResult(
        skill_id="candlestick",
        skill_name="K线形态",
        agent_id="technical",
        signal=_signal_from_score(score),
        score=score,
        data={
            "patterns_detected": patterns,
            "pattern_labels":    labels,
            "bull_count":        bull_count,
            "bear_count":        bear_count,
            "score_adjustment":  round(score_adj, 1),
            "data_as_of":        data_as_of,
        },
        summary=summary,
        available=True,
    )