"""
Skill 4: 波动率状态 — ATR(14) + 20日历史波动率 + 1年分位 → 定投倍数建议。

说明:
    score固定5.0，signal固定NEUTRAL
    本Skill不判断多空方向，专门输出dca_multiplier供SynthesisAgent使用
    波动率越低 → dca_multiplier越高（低波动适合加大定投）
    波动率越高 → dca_multiplier越低（高波动建议保守）
"""

import numpy as np
import pandas as pd
from data_adapter import DataAdapter
from data_types import SkillResult, Signal


def calc_volatility(adapter: DataAdapter) -> SkillResult:
    df = adapter.get_gold_daily(years=1)

    # 空数据保护
    if df is None or len(df) < 25:
        return SkillResult(
            skill_id="volatility", skill_name="波动率状态",
            agent_id="technical", signal=Signal.NEUTRAL, score=5.0,
            data={"dca_multiplier": 1.0},
            summary="数据不足，使用默认定投倍数1.0", available=False,
        )

    closes = df["close"]
    highs  = df["high"]
    lows   = df["low"]
    data_as_of = df.index[-1].strftime("%Y-%m-%d") if hasattr(df.index[-1], "strftime") \
        else str(df.index[-1])[:10]

    # ── ATR(14)：简单滚动均值（业界通用简化版）────────────────────
    tr = pd.DataFrame({
        "hl": highs - lows,
        "hc": (highs - closes.shift(1)).abs(),
        "lc": (lows  - closes.shift(1)).abs(),
    }).max(axis=1)
    atr_series = tr.rolling(14).mean()
    atr        = round(float(atr_series.iloc[-1]), 2)
    atr_pct    = round(atr / float(closes.iloc[-1]) * 100, 3)   # ATR占价格百分比

    # ── 历史波动率（20日年化）────────────────────────────────────
    log_ret    = np.log(closes / closes.shift(1)).dropna()
    vol_series = log_ret.rolling(20).std().dropna()

    if len(vol_series) == 0:
        return SkillResult(
            skill_id="volatility", skill_name="波动率状态",
            agent_id="technical", signal=Signal.NEUTRAL, score=5.0,
            data={"dca_multiplier": 1.0},
            summary="波动率计算数据不足", available=False,
        )

    current_vol  = float(vol_series.iloc[-1])
    hist_vol_ann = round(current_vol * np.sqrt(252), 4)   # 年化

    # ── 波动率1年分位 ────────────────────────────────────────────
    hist_1y       = vol_series.iloc[-252:] if len(vol_series) >= 252 else vol_series
    vol_percentile = round(float((hist_1y < current_vol).mean() * 100), 1)

    # ── 波动率趋势：与20日前对比 ─────────────────────────────────
    if len(vol_series) >= 22:
        vol_prev  = float(vol_series.iloc[-22])
        vol_ratio = current_vol / vol_prev if vol_prev > 0 else 1.0
        if vol_ratio > 1.15:
            vol_trend = "快速上升"
        elif vol_ratio > 1.05:
            vol_trend = "温和上升"
        elif vol_ratio < 0.85:
            vol_trend = "快速下降"
        elif vol_ratio < 0.95:
            vol_trend = "温和下降"
        else:
            vol_trend = "基本平稳"
    else:
        vol_trend = "数据不足"

    # ── 波动率区间 ────────────────────────────────────────────────
    if vol_percentile < 20:
        regime = "极低波动"
    elif vol_percentile < 40:
        regime = "低波动"
    elif vol_percentile < 60:
        regime = "中等波动"
    elif vol_percentile < 80:
        regime = "高波动"
    else:
        regime = "极高波动"

    # ── DCA倍数：5档，分位越低倍数越高 ──────────────────────────
    if vol_percentile < 15:
        dca = 1.3
    elif vol_percentile < 30:
        dca = 1.2
    elif vol_percentile < 50:
        dca = 1.1
    elif vol_percentile < 70:
        dca = 1.0
    elif vol_percentile < 85:
        dca = 0.9
    else:
        dca = 0.8

    # 波动率快速上升时额外降低dca（趋势加速比高位本身更危险）
    if vol_trend == "快速上升" and dca > 0.8:
        dca = round(dca - 0.1, 1)

    return SkillResult(
        skill_id="volatility",
        skill_name="波动率状态",
        agent_id="technical",
        signal=Signal.NEUTRAL,
        score=5.0,
        data={
            "atr_14":           atr,
            "atr_pct":          atr_pct,
            "hist_vol_20d":     hist_vol_ann,
            "vol_percentile_1y": vol_percentile,
            "vol_regime":       regime,
            "vol_trend":        vol_trend,
            "dca_multiplier":   dca,
            "data_as_of":       data_as_of,
        },
        summary=(
            f"ATR={atr}（占价格{atr_pct}%），年化波动率{hist_vol_ann*100:.1f}%"
            f"，处于{regime}（1年{vol_percentile}%分位）"
            f"，趋势{vol_trend}，建议定投倍数{dca}x"
        ),
        available=True,
    )