"""
Skill 3: 动量指标 — RSI(14) + MACD(12,26,9) + 布林带%B 综合评分。

RSI: Wilder平滑（ewm com=13），7档评分
MACD: histogram扩张/收缩 × 正负 → 4档，金叉/死叉微调
布林带: %B 5档，含突破上下轨的极端场景
三者等权平均 → 综合score
"""

from data_adapter import DataAdapter
from data_types import SkillResult, Signal
from skills.price import _signal_from_score


def calc_momentum(adapter: DataAdapter) -> SkillResult:
    df = adapter.get_gold_daily(years=1)

    # 空数据保护
    if df is None or len(df) < 30:
        return SkillResult(
            skill_id="momentum", skill_name="动量指标",
            agent_id="technical", signal=Signal.UNAVAILABLE, score=5.0,
            data={}, summary="价格数据不足，无法计算动量指标", available=False,
        )

    closes = df["close"]
    data_as_of = df.index[-1].strftime("%Y-%m-%d") if hasattr(df.index[-1], "strftime") \
        else str(df.index[-1])[:10]

    # ── RSI(14)：Wilder平滑 ────────────────────────────────────────
    delta    = closes.diff()
    gain     = delta.clip(lower=0)
    loss     = (-delta).clip(lower=0)
    avg_gain = float(gain.ewm(com=13, adjust=False).mean().iloc[-1])   # Wilder smoothing
    avg_loss = float(loss.ewm(com=13, adjust=False).mean().iloc[-1])
    rs       = avg_gain / avg_loss if avg_loss > 0 else 100.0
    rsi      = round(100.0 - 100.0 / (1.0 + rs), 1)

    if rsi < 20:
        rsi_score, rsi_sig = 9.5, "极度超卖"
    elif rsi < 30:
        rsi_score, rsi_sig = 8.0, "超卖"
    elif rsi < 45:
        rsi_score, rsi_sig = 6.0, "偏弱"
    elif rsi < 55:
        rsi_score, rsi_sig = 5.0, "中性"
    elif rsi < 70:
        rsi_score, rsi_sig = 4.0, "偏强"
    elif rsi < 80:
        rsi_score, rsi_sig = 2.0, "超买"
    else:
        rsi_score, rsi_sig = 1.0, "极度超买"

    # ── MACD(12,26,9) ─────────────────────────────────────────────
    ema12        = closes.ewm(span=12, adjust=False).mean()
    ema26        = closes.ewm(span=26, adjust=False).mean()
    macd_line    = ema12 - ema26
    signal_line  = macd_line.ewm(span=9, adjust=False).mean()
    hist_series  = macd_line - signal_line         # 完整histogram序列
    macd_hist    = float(hist_series.iloc[-1])
    hist_prev    = float(hist_series.iloc[-2]) if len(hist_series) >= 2 else macd_hist
    hist_expand  = macd_hist > hist_prev           # histogram是否在扩张

    # 金叉/死叉
    if len(macd_line) >= 2:
        if macd_line.iloc[-2] <= signal_line.iloc[-2] and macd_line.iloc[-1] > signal_line.iloc[-1]:
            macd_cross = "金叉"
        elif macd_line.iloc[-2] >= signal_line.iloc[-2] and macd_line.iloc[-1] < signal_line.iloc[-1]:
            macd_cross = "死叉"
        else:
            macd_cross = "无"
    else:
        macd_cross = "无"

    # 4档：histogram正负 × 扩张收缩
    if macd_hist > 0 and hist_expand:
        macd_score = 7.5     # 上穿且动量增强
    elif macd_hist > 0 and not hist_expand:
        macd_score = 5.5     # 上穿但动量开始减弱
    elif macd_hist <= 0 and not hist_expand:
        macd_score = 2.5     # 下穿且动量继续走弱
    else:
        macd_score = 4.0     # 下穿但动量开始收窄（潜在反转）

    # 金叉/死叉微调 ±0.5
    if macd_cross == "金叉":
        macd_score = min(9.0, macd_score + 0.5)
    elif macd_cross == "死叉":
        macd_score = max(1.0, macd_score - 0.5)

    # ── 布林带%B(20, 2) ───────────────────────────────────────────
    roll20    = closes.rolling(20)
    sma20     = float(roll20.mean().iloc[-1])
    std20     = float(roll20.std().iloc[-1])
    bb_upper  = sma20 + 2 * std20
    bb_lower  = sma20 - 2 * std20

    if bb_upper != bb_lower:
        bb_pct_b = round((float(closes.iloc[-1]) - bb_lower) / (bb_upper - bb_lower), 3)
    else:
        bb_pct_b = 0.5

    # 5档：含突破上下轨极端场景
    if bb_pct_b < 0:
        bb_score, bb_sig = 9.0, "下轨突破（强超卖）"
    elif bb_pct_b < 0.2:
        bb_score, bb_sig = 7.5, "下轨附近"
    elif bb_pct_b <= 0.8:
        bb_score, bb_sig = 5.0, "中轨区间"
    elif bb_pct_b <= 1.0:
        bb_score, bb_sig = 2.5, "上轨附近"
    else:
        bb_score, bb_sig = 1.0, "上轨突破（强超买）"

    # ── 综合评分：三者等权平均 ────────────────────────────────────
    score = round((rsi_score + macd_score + bb_score) / 3.0, 1)
    score = max(1.0, min(9.0, score))

    return SkillResult(
        skill_id="momentum",
        skill_name="动量指标",
        agent_id="technical",
        signal=_signal_from_score(score),
        score=score,
        data={
            "rsi_14":       rsi,
            "rsi_signal":   rsi_sig,
            "rsi_score":    rsi_score,
            "macd_hist":    round(macd_hist, 4),
            "macd_cross":   macd_cross,
            "hist_expanding": hist_expand,
            "macd_score":   macd_score,
            "bb_percent_b": bb_pct_b,
            "bb_signal":    bb_sig,
            "bb_score":     bb_score,
            "data_as_of":   data_as_of,
        },
        summary=(
            f"RSI {rsi}（{rsi_sig}）"
            f" | MACD柱{'扩张' if hist_expand else '收缩'}{'' if macd_cross == '无' else '·' + macd_cross}"
            f" | 布林带%B={bb_pct_b:.2f}（{bb_sig}）"
        ),
        available=True,
    )