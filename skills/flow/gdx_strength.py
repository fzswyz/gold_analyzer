"""
Skill 14: GDX矿业股强度 — GDX vs 黄金相对表现，领先/滞后判定。

矿业股通常领先金价 1-4 周，GDX 相对黄金走强 = 资金看多金价。

评分逻辑:
    层1 - 近1月相对表现差（5档）：正数=GDX跑赢=看多信号
    层2 - GDX自身20日EMA趋势调节（±0.5）
"""

from data_adapter import DataAdapter
from data_types import SkillResult, Signal
from skills.flow import _signal_from_score

WINDOW_1M = 21   # 统一用21个交易日作为"近1月"


def get_gdx_strength(adapter: DataAdapter) -> SkillResult:
    df = adapter.get_gdx_daily(months=3)

    if df is None or len(df) < WINDOW_1M + 20:   # 至少需要1月窗口 + EMA预热
        return SkillResult(
            skill_id="gdx_strength", skill_name="矿业股强度",
            agent_id="flow", signal=Signal.UNAVAILABLE, score=5.0,
            data={}, summary="GDX数据暂不可用", available=False,
        )

    gdx_close  = df["close"] if "close" in df.columns else df.iloc[:, 0]
    data_as_of = df.index[-1].strftime("%Y-%m-%d") if hasattr(df.index[-1], "strftime") \
        else str(df.index[-1])[:10]

    # GDX 近1月收益
    gdx_1m_ret = round(
        float((gdx_close.iloc[-1] / gdx_close.iloc[-WINDOW_1M] - 1) * 100), 2
    ) if len(gdx_close) >= WINDOW_1M else 0.0

    # 黄金近1月收益（窗口与GDX统一）
    gold_df    = adapter.get_gold_daily(years=1)
    gold_1m_ret = 0.0
    if gold_df is not None and len(gold_df) >= WINDOW_1M:   # 修正：只需WINDOW_1M天
        gold_close  = gold_df["close"]
        gold_1m_ret = round(
            float((gold_close.iloc[-1] / gold_close.iloc[-WINDOW_1M] - 1) * 100), 2
        )

    # 相对表现差：正数 = GDX 跑赢黄金
    relative = round(gdx_1m_ret - gold_1m_ret, 2)

    # GDX 20日EMA趋势斜率
    ema20       = gdx_close.ewm(span=20, adjust=False).mean()
    trend_slope = round(
        float((ema20.iloc[-1] / ema20.iloc[-20] - 1) * 100), 2
    ) if len(ema20) >= 20 else 0.0

    # ── 层1：相对表现5档 ─────────────────────────────────────────
    if relative > 5:
        base_score = 8.0
        direction  = "大幅领先"
    elif relative > 2:
        base_score = 6.5
        direction  = "领先"
    elif relative > -2:
        base_score = 5.0
        direction  = "基本同步"
    elif relative > -5:
        base_score = 3.5
        direction  = "滞后"
    else:
        base_score = 2.0
        direction  = "大幅滞后"

    # ── 层2：GDX自身趋势调节 ────────────────────────────────────
    if trend_slope > 3:
        trend_adj = +0.5
    elif trend_slope < -3:
        trend_adj = -0.5
    else:
        trend_adj = 0.0

    score = round(max(1.0, min(9.0, base_score + trend_adj)), 1)

    # 结论描述
    if score >= 7:
        conclusion = "矿业股强势领跑，资金看多金价信号明确"
    elif score >= 6:
        conclusion = "矿业股小幅跑赢，资金情绪偏积极"
    elif score >= 4.5:
        conclusion = "矿业股与金价同步，方向信号不明"
    elif score >= 3:
        conclusion = "矿业股跑输金价，资金情绪偏谨慎"
    else:
        conclusion = "矿业股大幅滞后，领先指标发出看空信号"

    return SkillResult(
        skill_id="gdx_strength",
        skill_name="矿业股强度",
        agent_id="flow",
        signal=_signal_from_score(score),
        score=score,
        data={
            "gdx_1m_return":        round(gdx_1m_ret, 2),
            "gold_1m_return":       round(gold_1m_ret, 2),
            "relative_performance": relative,
            "gdx_trend_slope_20d":  trend_slope,
            "trend_adj":            trend_adj,
            "data_as_of":           data_as_of,
        },
        summary=(
            f"GDX近1月{gdx_1m_ret:+.1f}%，黄金{gold_1m_ret:+.1f}%"
            f"，相对{direction}{abs(relative):.1f}个百分点"
            f"；{conclusion}"
        ),
        available=True,
    )