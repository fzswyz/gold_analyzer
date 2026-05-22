"""
Skill 6: 支撑压力区间 — 局部极值法识别近120日关键支撑/压力位。

算法:
    滑动窗口(window=5)找局部高低点 → 按0.5%阈值聚类合并相邻位 →
    取高于当前价的最近3个压力位，低于当前价的最近3个支撑位

评分:
    按距最近压力/支撑的距离分5档
    距压力越近 → score越低；距支撑越近 → score越高
"""

from data_adapter import DataAdapter
from data_types import SkillResult, Signal
from skills.price import _signal_from_score


def calc_support_resistance(adapter: DataAdapter) -> SkillResult:
    df = adapter.get_gold_daily(years=1)

    # 空数据保护
    if df is None or len(df) < 20:
        return SkillResult(
            skill_id="support_resistance", skill_name="支撑压力区间",
            agent_id="technical", signal=Signal.NEUTRAL, score=5.0,
            data={}, summary="数据不足，无法识别支撑压力区间", available=False,
        )

    df = df.iloc[-120:]
    highs   = df["high"].values
    lows    = df["low"].values
    current = float(df["close"].iloc[-1])
    data_as_of = df.index[-1].strftime("%Y-%m-%d") if hasattr(df.index[-1], "strftime") \
        else str(df.index[-1])[:10]

    def _find_levels(series: list, is_high: bool, window: int = 5) -> list:
        """找局部极值点"""
        levels = []
        for i in range(window, len(series) - window):
            window_vals = series[i - window: i + window + 1]
            if is_high and series[i] >= max(window_vals):
                levels.append(series[i])
            elif not is_high and series[i] <= min(window_vals):
                levels.append(series[i])
        return sorted(set(round(x, 1) for x in levels))

    def _cluster_levels(levels: list, threshold_pct: float = 0.5) -> list:
        """合并距离在threshold_pct%以内的相邻位"""
        if not levels:
            return []
        clustered = [levels[0]]
        for lv in levels[1:]:
            ref = clustered[-1]
            if abs(lv - ref) / ref * 100 <= threshold_pct:
                clustered[-1] = round((ref + lv) / 2, 1)  # 合并取均值
            else:
                clustered.append(lv)
        return clustered

    raw_res = _find_levels(highs, is_high=True)
    raw_sup = _find_levels(lows,  is_high=False)

    resistances = _cluster_levels([r for r in raw_res if r > current])
    supports    = _cluster_levels([s for s in raw_sup if s < current])

    nearest_res = resistances[0]  if resistances else round(current * 1.03, 1)
    nearest_sup = supports[-1]    if supports    else round(current * 0.97, 1)

    dist_res = round((nearest_res / current - 1) * 100, 2)   # 正值：压力在上方
    dist_sup = round((nearest_sup / current - 1) * 100, 2)   # 负值：支撑在下方

    dist_res_abs = abs(dist_res)
    dist_sup_abs = abs(dist_sup)

    # 5档评分：压力近 → 低分，支撑近 → 高分
    if dist_res_abs < 0.8:
        score = 2.5
        zone  = "贴近压力位，上方空间极小"
    elif dist_res_abs < 1.5:
        score = 3.5
        zone  = "接近压力位"
    elif dist_sup_abs < 0.8:
        score = 7.5
        zone  = "贴近支撑位，下方支撑极强"
    elif dist_sup_abs < 1.5:
        score = 6.5
        zone  = "接近支撑位"
    else:
        score = 5.0
        zone  = "处于区间中部"

    # 压力支撑均很远（区间宽松）：轻微偏多（上方空间充足）
    if dist_res_abs > 3.0 and dist_sup_abs > 3.0:
        score = 5.5
        zone  = "处于宽幅区间，上方压力较远"

    return SkillResult(
        skill_id="support_resistance",
        skill_name="支撑压力区间",
        agent_id="technical",
        signal=_signal_from_score(score),
        score=score,
        data={
            "resistance_levels":      resistances[:3],
            "support_levels":         supports[-3:],
            "nearest_resistance":     nearest_res,
            "nearest_support":        nearest_sup,
            "dist_to_resistance_pct": dist_res,
            "dist_to_support_pct":    dist_sup,
            "zone_description":       zone,
            "data_as_of":             data_as_of,
        },
        summary=(
            f"压力{nearest_res}（距今+{dist_res_abs}%）"
            f"，支撑{nearest_sup}（距今-{dist_sup_abs}%）"
            f"，{zone}"
        ),
        available=True,
    )