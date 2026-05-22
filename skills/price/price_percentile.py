"""
Skill 1: 历史价格分位 — 评估当前金价在近1/3/5年中的相对位置。

评分逻辑:
    以近3年分位为主维度，分位越高代表越贵，score越低
    score = 10 - percentile_3y / 10（线性映射）
    分位100% → score=0，分位0% → score=10，分位50% → score=5

fwd_return计算:
    将历史价格按近3年分位分为10个桶（0-10%, 10-20%, ...）
    统计当前所在分桶内，历史上21/63日后的平均实际涨跌幅
"""

import numpy as np
import pandas as pd
from data_adapter import DataAdapter
from data_types import SkillResult, Signal
from skills.price import _signal_from_score


def calc_price_percentile(adapter: DataAdapter) -> SkillResult:
    df = adapter.get_gold_daily(years=5)

    # 空数据保护
    if df is None or len(df) < 63:
        return SkillResult(
            skill_id="price_percentile", skill_name="历史价格分位",
            agent_id="technical", signal=Signal.UNAVAILABLE, score=5.0,
            data={}, summary="价格数据不足，无法计算历史分位", available=False,
        )

    closes = df["close"].reset_index(drop=True)
    current = float(closes.iloc[-1])
    data_as_of = str(df.index[-1])[:10] if hasattr(df.index[-1], 'strftime') \
        else str(df.get("date", pd.Series([""]))[-1:].values[0])[:10]

    def _pct(window: int) -> float:
        w = min(window, len(closes))
        return round(float((closes.iloc[-w:] < current).mean() * 100), 1)

    p1y = _pct(252)
    p3y = _pct(252 * 3)
    p5y = _pct(252 * 5)

    # fwd_return：按近3年分位分桶，统计历史同分桶后的实际涨跌幅
    # 只用有足够前瞻期的历史数据（排除最近63日）
    hist = closes.iloc[:-63] if len(closes) > 126 else closes
    if len(hist) >= 63:
        hist_3y_window = hist.iloc[-252 * 3:] if len(hist) >= 252 * 3 else hist
        bucket_low  = int(p3y // 10) * 10          # e.g. p3y=73 → bucket=70
        bucket_high = bucket_low + 10

        # 找出历史上处于当前分桶的交易日
        pct_rank = hist_3y_window.rank(pct=True) * 100
        in_bucket = (pct_rank >= bucket_low) & (pct_rank < bucket_high)

        fwd_1m_vals, fwd_3m_vals = [], []
        for idx in hist_3y_window[in_bucket].index:
            if idx + 21 < len(closes):
                fwd_1m_vals.append(
                    (float(closes.iloc[idx + 21]) / float(closes.iloc[idx]) - 1) * 100
                )
            if idx + 63 < len(closes):
                fwd_3m_vals.append(
                    (float(closes.iloc[idx + 63]) / float(closes.iloc[idx]) - 1) * 100
                )

        fwd_1m = round(float(np.mean(fwd_1m_vals)), 1) if fwd_1m_vals else 0.0
        fwd_3m = round(float(np.mean(fwd_3m_vals)), 1) if fwd_3m_vals else 0.0
    else:
        fwd_1m, fwd_3m = 0.0, 0.0

    # 评分：线性映射，分位越高越贵，score越低
    score = round(max(1.0, min(9.0, 10.0 - p3y / 10.0)), 1)

    # 区间描述
    if p3y > 80:
        level_desc = "历史高位区间，估值明显偏贵"
    elif p3y > 60:
        level_desc = "中高位区间，估值略偏贵"
    elif p3y > 40:
        level_desc = "合理区间"
    elif p3y > 20:
        level_desc = "中低位区间，估值略偏便宜"
    else:
        level_desc = "历史低位区间，估值明显偏便宜"

    return SkillResult(
        skill_id="price_percentile",
        skill_name="历史价格分位",
        agent_id="technical",
        signal=_signal_from_score(score),
        score=score,
        data={
            "current_price":   round(current, 2),
            "percentile_1y":   p1y,
            "percentile_3y":   p3y,
            "percentile_5y":   p5y,
            "fwd_return_1m":   fwd_1m,
            "fwd_return_3m":   fwd_3m,
            "price_bucket":    f"{int(p3y // 10) * 10}-{int(p3y // 10) * 10 + 10}%",
            "data_as_of":      data_as_of,
        },
        summary=(
            f"当前金价{current:.1f}，处于近3年第{p3y}%分位（{level_desc}）"
            f"，历史处于此分位区间后1月平均涨跌幅{fwd_1m:+.1f}%"
            f"、3月{fwd_3m:+.1f}%"
        ),
        available=True,
    )