"""
Skill 17: 事件统计 — FOMC前后金价历史统计 + 当前位置判定。

统计方法:
    遍历过去3年FOMC日期，计算各次会议前5日/后5日金价实际涨跌幅
    基于统计均值和胜率判断当前所处位置的历史概率

评分逻辑:
    若当前处于FOMC前5日窗口：结合历史pre-FOMC统计给分
    若当前处于FOMC后5日窗口：结合历史post-FOMC统计给分
    其余时间：5.0（无事件催化）
"""

import numpy as np
import pandas as pd
from datetime import datetime
from data_adapter import DataAdapter
from data_types import SkillResult, Signal
from skills.season import _signal_from_score

# 历史FOMC日期（用于统计）
FOMC_DATES_PAST = [
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15",
    "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14",
    "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12",
    "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07",
]

# 未来FOMC日期（用于倒计时）
FOMC_DATES_FUTURE = [
    "2025-06-17", "2025-07-29", "2025-09-16", "2025-11-04", "2025-12-09",
    "2026-01-27", "2026-03-17", "2026-05-05",
]

PRE_WINDOW  = 5   # FOMC前5个交易日
POST_WINDOW = 5   # FOMC后5个交易日


def _calc_fomc_stats(gold_df: pd.DataFrame, past_dates: list) -> tuple:
    """
    从历史金价数据计算FOMC前后平均涨跌幅。
    返回: (pre_avg, post_avg, post_win_rate, sample_count)
    """
    if gold_df is None or len(gold_df) < 30:
        return 0.3, -0.1, 0.45, 0

    # 确保DatetimeIndex
    if not isinstance(gold_df.index, pd.DatetimeIndex):
        return 0.3, -0.1, 0.45, 0

    gold_close = gold_df["close"]
    idx_dates  = gold_df.index.tz_localize(None).normalize()

    pre_rets, post_rets = [], []

    for fomc_str in past_dates:
        fomc_ts = pd.Timestamp(fomc_str).normalize()

        # 找FOMC当日或最近之后的交易日位置
        mask = idx_dates >= fomc_ts
        if not mask.any():
            continue
        fomc_pos = int(mask.argmax())

        # 前5日收益：fomc_pos-PRE_WINDOW → fomc_pos
        pre_pos = fomc_pos - PRE_WINDOW
        if pre_pos >= 0:
            try:
                base = float(gold_close.iloc[pre_pos])
                end  = float(gold_close.iloc[fomc_pos])
                if base > 0:
                    pre_rets.append((end / base - 1) * 100)
            except IndexError:
                pass

        # 后5日收益：fomc_pos → fomc_pos+POST_WINDOW
        post_pos = fomc_pos + POST_WINDOW
        if post_pos < len(gold_close):
            try:
                base = float(gold_close.iloc[fomc_pos])
                end  = float(gold_close.iloc[post_pos])
                if base > 0:
                    post_rets.append((end / base - 1) * 100)
            except IndexError:
                pass

    n            = len(post_rets)
    pre_avg      = round(float(np.mean(pre_rets)),  2) if pre_rets  else 0.3
    post_avg     = round(float(np.mean(post_rets)), 2) if post_rets else -0.1
    post_win_rate = round(float(np.mean([r > 0 for r in post_rets])), 2) if post_rets else 0.45

    return pre_avg, post_avg, post_win_rate, n


def get_event_stats(adapter: DataAdapter) -> SkillResult:
    today    = datetime.now()
    all_dts  = {d: datetime.strptime(d, "%Y-%m-%d")
                for d in FOMC_DATES_PAST + FOMC_DATES_FUTURE}

    past_dts   = sorted([dt for dt in all_dts.values() if dt <= today])
    future_dts = sorted([dt for dt in all_dts.values() if dt > today])

    next_fomc  = future_dts[0] if future_dts else None
    last_fomc  = past_dts[-1]  if past_dts   else None

    days_to    = (next_fomc - today).days  if next_fomc else 999
    days_since = (today - last_fomc).days  if last_fomc else 999

    # 从历史数据计算统计
    gold_df = adapter.get_gold_daily(years=4)
    fomc_pre5d_avg, fomc_post5d_avg, fomc_post5d_win_rate, sample_n = \
        _calc_fomc_stats(gold_df, FOMC_DATES_PAST)

    data_as_of = today.strftime("%Y-%m-%d")

    # ── 评分：基于当前所处FOMC窗口位置 ──────────────────────────
    if days_to <= PRE_WINDOW:
        # 处于FOMC前窗口，结合历史pre-FOMC规律
        position = "pre_fomc"
        if fomc_pre5d_avg > 1.0:
            score = 7.0
        elif fomc_pre5d_avg > 0.3:
            score = 6.0
        elif fomc_pre5d_avg < -1.0:
            score = 3.5
        elif fomc_pre5d_avg < -0.3:
            score = 4.5
        else:
            score = 5.5   # 临近FOMC有事件波动溢价

    elif days_since <= POST_WINDOW:
        # 处于FOMC后窗口，结合历史post-FOMC规律
        position = "post_fomc"
        if fomc_post5d_avg > 1.0:
            score = 6.5
        elif fomc_post5d_avg > 0.3:
            score = 5.5
        elif fomc_post5d_avg < -1.0:
            score = 3.0
        elif fomc_post5d_avg < -0.3:
            score = 4.0
        else:
            score = 5.0

    else:
        position = "between"
        score    = 5.0   # 无事件催化，中性

    score = round(score, 1)

    # 描述
    position_desc = {
        "pre_fomc":  f"处于FOMC前{days_to}日窗口，历史pre-FOMC金价平均{fomc_pre5d_avg:+.2f}%",
        "post_fomc": f"处于FOMC后{days_since}日窗口，历史post-FOMC金价平均{fomc_post5d_avg:+.2f}%",
        "between":   f"距下次FOMC还有{days_to}日，短期无事件催化",
    }[position]

    return SkillResult(
        skill_id="event_stats",
        skill_name="事件统计",
        agent_id="season",
        signal=_signal_from_score(score),
        score=score,
        data={
            "fomc_pre5d_avg":      fomc_pre5d_avg,
            "fomc_post5d_avg":     fomc_post5d_avg,
            "fomc_post5d_win_rate": fomc_post5d_win_rate,
            "fomc_sample_count":   sample_n,
            "next_fomc_date":      next_fomc.strftime("%Y-%m-%d") if next_fomc else "待更新",
            "last_fomc_date":      last_fomc.strftime("%Y-%m-%d") if last_fomc else "N/A",
            "days_to_fomc":        days_to,
            "days_since_fomc":     days_since,
            "current_position":    position,
            "data_as_of":          data_as_of,
        },
        summary=(
            f"下次FOMC：{next_fomc.strftime('%Y-%m-%d') if next_fomc else '待定'}"
            f"，{position_desc}"
            + (f"（基于{sample_n}次历史会议统计）" if sample_n > 0 else "")
        ),
        available=True,
    )