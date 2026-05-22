from __future__ import annotations
"""Agent 4: 资金流向 — 资金流聚合，背离检测，跨市场验证。

双路径:
- LLM路径（API key可用时）: Python取数 → ContextBuilder → Role Card → Claude → 结构化结果
- Python路径（fallback）: 资金流聚合 + 背离检测 + 跨市场验证
"""

import asyncio
import logging
import numpy as np

from data_adapter import DataAdapter
from agents.base_agent import BaseAgent
from data_types import AgentResult, SkillResult, Signal
from skills.flow import (
    get_cot_analysis, get_etf_flows, get_sge_premium,
    get_gdx_strength, get_central_bank,
)
from context_builders import build_flow_context
from role_cards import FLOW_ANALYST_CARD
from llm_skill_harness import run_llm_skill, LLMSkillSpec

logger = logging.getLogger("gold_analyzer.agent.flow")


class FlowAgent(BaseAgent):
    AGENT_ID = "flow"
    AGENT_NAME = "资金流向Agent"

    async def run(self, query: str = "") -> AgentResult:
        loop = asyncio.get_event_loop()

        # 1. 并发执行5个资金流向Skill
        skill_fns = [get_cot_analysis, get_etf_flows, get_sge_premium,
                     get_gdx_strength, get_central_bank]
        tasks = [loop.run_in_executor(None, fn, self.adapter) for fn in skill_fns]
        skill_results: list[SkillResult] = list(await asyncio.gather(*tasks))

        # 2. 聚合资金流 + 背离检测（LLM和Python路径共用）
        flow_score, flow_direction = self._aggregate_flows(skill_results)
        divergence = await loop.run_in_executor(None, self._detect_divergence)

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
                data={"llm_scored": True, "flow_direction": flow_direction, **llm_data},
            )

        # 4. Python fallback
        score, signal = self._compute_flow_score(skill_results, flow_direction, divergence)
        summary = self._build_summary(skill_results, flow_direction, divergence, score, signal)

        return AgentResult(
            agent_id=self.AGENT_ID,
            agent_name=self.AGENT_NAME,
            skill_results=skill_results,
            agent_signal=signal,
            agent_score=score,
            agent_summary=summary,
            data={
                "divergence_type": divergence.get("type", "no_divergence"),
                "divergence_detail": divergence.get("detail", ""),
                "flow_direction": flow_direction,
                "llm_scored": False,
            },
        )

    def _try_llm_path(self) -> tuple | None:
        """尝试LLM路径。成功返回(score, signal, summary, data)，失败返回None。"""
        try:
            context, _ = build_flow_context(self.adapter)
            spec = LLMSkillSpec(
                skill_id="flow",
                skill_name="资金流向分析",
                agent_id="flow",
                role_card=FLOW_ANALYST_CARD,
                max_tokens=1200,
            )
            result = run_llm_skill(spec, context)
            if not result.available:
                return None

            data = result.data
            div = data.get("divergence", {})
            return (
                result.score,
                result.signal,
                result.summary,
                {
                    "divergence_type": div.get("type", "no_divergence") if isinstance(div, dict) else "no_divergence",
                    "divergence_detail": div.get("description", "") if isinstance(div, dict) else "",
                    "smart_money_stance": data.get("smart_money_stance", ""),
                    "flow_direction": data.get("flow_direction", ""),
                },
            )
        except Exception as e:
            logger.warning(f"flow_llm_path_failed: {e}")
            return None

    def _aggregate_flows(self, skill_results: list[SkillResult]) -> tuple[float, str]:
        available = [s for s in skill_results if s.available]
        if not available:
            return 5.0, "数据不足"

        dims = {}
        for sr in available:
            normalized = (sr.score - 5.0) / 5.0
            dims[sr.skill_id] = normalized

        w = {
            "cot": 0.30, "etf_flows": 0.20, "sge_premium": 0.20,
            "gdx_strength": 0.15, "central_bank": 0.15,
        }
        net = sum(dims.get(k, 0) * w.get(k, 0.15) for k in dims)
        flow_score = round(5.0 + net * 5.0, 1)

        if net > 0.2:
            direction = "资金全面流入"
        elif net > 0:
            direction = "资金温和流入"
        elif net > -0.2:
            direction = "资金小幅流出"
        else:
            direction = "资金明显流出"

        return flow_score, direction

    def _detect_divergence(self) -> dict:
        try:
            gold = self.adapter.get_gold_daily(years=1)
            cot = self.adapter.get_cot_data(weeks=52)

            gold_close = gold["close"]
            gold_1m_ret = float((gold_close.iloc[-1] / gold_close.iloc[-22] - 1) * 100) if len(gold_close) >= 22 else 0

            cot_net = cot["net_long"]
            cot_1m_chg = float(cot_net.iloc[-1] - cot_net.iloc[-4]) if len(cot_net) >= 4 else 0

            if gold_1m_ret > 2 and cot_1m_chg < -5000:
                return {"type": "bearish_divergence", "detail": "金价上涨但投机净多减少，上涨动力减弱"}
            if gold_1m_ret < -2 and cot_1m_chg > 5000:
                return {"type": "bullish_divergence", "detail": "金价下跌但投机净多增加，可能是逢低吸纳"}
            return {"type": "no_divergence", "detail": "价格与持仓方向一致"}
        except Exception:
            return {"type": "no_divergence", "detail": ""}

    def _compute_flow_score(self, skill_results: list[SkillResult], flow_direction: str,
                            divergence: dict) -> tuple[float, Signal]:
        available = [s for s in skill_results if s.available]
        if not available:
            return 5.0, Signal.NEUTRAL

        base_score = sum(s.score for s in available) / len(available)

        div_adj = 0
        if divergence["type"] == "bearish_divergence":
            div_adj = -0.5
        elif divergence["type"] == "bullish_divergence":
            div_adj = 0.5

        score = round(max(1.0, min(9.0, base_score + div_adj)), 1)
        signal = Signal.BULLISH if score >= 6 else Signal.BEARISH if score <= 4 else Signal.NEUTRAL
        return score, signal

    def _build_summary(self, skill_results: list[SkillResult], flow_direction: str,
                       divergence: dict, score: float, signal: Signal) -> str:
        available = [s for s in skill_results if s.available]
        bull_count = sum(1 for s in available if s.signal == Signal.BULLISH)
        bear_count = sum(1 for s in available if s.signal == Signal.BEARISH)
        div_str = f" | 背离预警：{divergence['detail']}" if divergence["type"] != "no_divergence" else ""

        return (
            f"资金面综合评分 {score}/10（{signal.value}）| "
            f"{flow_direction}（多头信号{bull_count}个，空头信号{bear_count}个）"
            + div_str
        )
