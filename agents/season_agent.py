from __future__ import annotations
"""Agent 5: 季节统计 — 动态FOMC日历，多年度季节模式对比，节日效应。

双路径:
- LLM路径（API key可用时）: Python取数 → ContextBuilder → Role Card → Claude → 结构化结果
- Python路径（fallback）: 月度季节性 + 事件统计 + 季节背景调节
"""

import asyncio
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from data_adapter import DataAdapter
from agents.base_agent import BaseAgent
from data_types import AgentResult, SkillResult, Signal
from skills.season import get_seasonality, get_event_stats
from context_builders import build_season_context
from role_cards import SEASON_ANALYST_CARD
from llm_skill_harness import run_llm_skill, LLMSkillSpec

logger = logging.getLogger("gold_analyzer.agent.season")

CN_GOLD_SEASONS = {
    1: "春节备货旺季",
    2: "春节消费高峰",
    5: "五一婚庆旺季",
    9: "国庆备货期",
    10: "国庆消费旺季",
    12: "年末结算备货",
}


class SeasonAgent(BaseAgent):
    AGENT_ID = "season"
    AGENT_NAME = "季节统计Agent"

    async def run(self, query: str = "") -> AgentResult:
        loop = asyncio.get_event_loop()

        # 1. 执行两个季节Skill
        tasks = [
            loop.run_in_executor(None, get_seasonality, self.adapter),
            loop.run_in_executor(None, get_event_stats, self.adapter),
        ]
        skill_results: list[SkillResult] = list(await asyncio.gather(*tasks))

        # 2. 当前月份的季节背景
        season_context = self._get_season_context()

        # 3. 尝试LLM路径
        llm_result = await loop.run_in_executor(None, self._try_llm_path)
        if llm_result is not None:
            score, signal, summary, llm_data = llm_result
            return AgentResult(
                agent_id=self.AGENT_ID,
                agent_name=self.AGENT_NAME,
                skill_results=skill_results,
                agent_signal=signal,
                agent_score=score,
                agent_summary=summary,
                data={
                    "month": season_context["month"],
                    "quarter": season_context["quarter"],
                    "cn_label": season_context["cn_label"],
                    "diwali_window": season_context["diwali_window"],
                    "holiday_thin": season_context["holiday_thin"],
                    "quarter_end": season_context["quarter_end"],
                    "llm_scored": True,
                    **llm_data,
                },
            )

        # 4. Python fallback
        score, signal = self._compute_season_score(skill_results, season_context)
        summary = self._build_summary(skill_results, season_context, score, signal)

        return AgentResult(
            agent_id=self.AGENT_ID,
            agent_name=self.AGENT_NAME,
            skill_results=skill_results,
            agent_signal=signal,
            agent_score=score,
            agent_summary=summary,
            data={
                "month": season_context["month"],
                "quarter": season_context["quarter"],
                "cn_label": season_context["cn_label"],
                "diwali_window": season_context["diwali_window"],
                "holiday_thin": season_context["holiday_thin"],
                "quarter_end": season_context["quarter_end"],
                "llm_scored": False,
            },
        )

    def _try_llm_path(self) -> tuple | None:
        """尝试LLM路径。成功返回(score, signal, summary, data)，失败返回None。"""
        try:
            context, _ = build_season_context(self.adapter)
            spec = LLMSkillSpec(
                skill_id="season",
                skill_name="季节性分析",
                agent_id="season",
                role_card=SEASON_ANALYST_CARD,
                max_tokens=600,
            )
            result = run_llm_skill(spec, context)
            if not result.available:
                return None

            data = result.data
            return (
                result.score,
                result.signal,
                result.summary,
                {
                    "season_note": data.get("season_note", ""),
                    "event_note": data.get("event_note", ""),
                },
            )
        except Exception as e:
            logger.warning(f"season_llm_path_failed: {e}")
            return None

    def _get_season_context(self) -> dict:
        today = datetime.now()
        month = today.month
        cn_label = CN_GOLD_SEASONS.get(month, "")
        diwali_window = month in (10, 11)
        holiday_thin = month in (12, 1)
        quarter_end = month in (3, 6, 9, 12)
        quarter = (month - 1) // 3 + 1

        return {
            "month": month,
            "quarter": quarter,
            "cn_label": cn_label,
            "diwali_window": diwali_window,
            "holiday_thin": holiday_thin,
            "quarter_end": quarter_end,
        }

    def _compute_season_score(self, skill_results: list[SkillResult], context: dict) -> tuple[float, Signal]:
        available = [s for s in skill_results if s.available]
        if not available:
            return 5.0, Signal.NEUTRAL

        base_score = sum(s.score for s in available) / len(available)

        adj = 0
        if context["cn_label"]:
            adj += 0.3
        if context["diwali_window"]:
            adj += 0.2
        if context["holiday_thin"]:
            adj -= 0.2

        score = round(max(1.0, min(9.0, base_score + adj)), 1)
        signal = Signal.BULLISH if score >= 6 else Signal.BEARISH if score <= 4 else Signal.NEUTRAL
        return score, signal

    def _build_summary(self, skill_results: list[SkillResult], context: dict,
                       score: float, signal: Signal) -> str:
        parts = [f"季节面综合评分 {score}/10（{signal.value}）"]

        for sr in skill_results:
            if sr.skill_id == "seasonality" and sr.available:
                parts.append(f"{sr.summary}")
            if sr.skill_id == "event_stats" and sr.available:
                days = sr.data.get("days_to_fomc", "?")
                parts.append(f"距FOMC {days} 天")

        if context["cn_label"]:
            parts.append(f"当前为{context['cn_label']}")

        return " | ".join(parts)
