from __future__ import annotations
"""Agent 3: 宏观因子 — 跨因子关联分析，宏观状态判定，政策路径评估。

双路径:
- LLM路径（API key可用时）: Python取数 → ContextBuilder → Role Card → Claude → 结构化结果
- Python路径（fallback）: 因子关联分析 + 宏观状态判定 + 政策路径评估
"""

import asyncio
import logging
import numpy as np

from data_adapter import DataAdapter
from agents.base_agent import BaseAgent
from data_types import AgentResult, SkillResult, Signal
from skills.macro import get_real_rates, get_dollar_signal, get_fed_policy, get_risk_sentiment
from context_builders import build_macro_context
from role_cards import MACRO_ANALYST_CARD
from llm_skill_harness import run_llm_skill, LLMSkillSpec

logger = logging.getLogger("gold_analyzer.agent.macro")


class MacroAgent(BaseAgent):
    AGENT_ID = "macro"
    AGENT_NAME = "宏观因子Agent"

    async def run(self, query: str = "") -> AgentResult:
        loop = asyncio.get_event_loop()

        # 1. 并发执行4个宏观Skill
        skills = [get_real_rates, get_dollar_signal, get_fed_policy, get_risk_sentiment]
        tasks = [loop.run_in_executor(None, fn, self.adapter) for fn in skills]
        skill_results: list[SkillResult] = list(await asyncio.gather(*tasks))

        # 2. 尝试LLM路径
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
                data={"llm_scored": True, **llm_data},
            )

        # 3. Python fallback
        macro_data = await loop.run_in_executor(None, self._gather_macro_data)
        regime = self._classify_macro_regime(macro_data)
        policy_path = self._assess_policy_path(macro_data)
        score, signal = self._compute_macro_score(skill_results, regime, policy_path)
        summary = self._build_summary(skill_results, regime, policy_path, score, signal)

        return AgentResult(
            agent_id=self.AGENT_ID,
            agent_name=self.AGENT_NAME,
            skill_results=skill_results,
            agent_signal=signal,
            agent_score=score,
            agent_summary=summary,
            data={"macro_regime": regime, "policy_path": policy_path, "llm_scored": False},
        )

    def _try_llm_path(self) -> tuple | None:
        """尝试LLM路径。成功返回(score, signal, summary, data)，失败返回None。"""
        try:
            context, _ = build_macro_context(self.adapter)
            spec = LLMSkillSpec(
                skill_id="macro",
                skill_name="宏观因子分析",
                agent_id="macro",
                role_card=MACRO_ANALYST_CARD,
                max_tokens=1200,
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
                    "macro_regime": data.get("macro_regime", ""),
                    "policy_path": data.get("policy_path", ""),
                    "dominant_factor": data.get("dominant_factor", ""),
                    "rate_assessment": data.get("rate_assessment", ""),
                    "policy_assessment": data.get("policy_assessment", ""),
                    "risk_note": data.get("risk_note", ""),
                },
            )
        except Exception as e:
            logger.warning(f"macro_llm_path_failed: {e}")
            return None

    def _gather_macro_data(self) -> dict:
        try:
            real = self.adapter.get_macro_series("real_rate_10y", years=3)
            dxy = self.adapter.get_macro_series("dxy", years=3)
            vix = self.adapter.get_macro_series("vix", years=3)
            fed = self.adapter.get_macro_series("fed_funds_rate", years=3)
            return {"real_rate": real, "dxy": dxy, "vix": vix, "fed_rate": fed}
        except Exception:
            return {}

    def _classify_macro_regime(self, data: dict) -> str:
        if not data or "real_rate" not in data:
            return "unknown"

        real = data["real_rate"]
        dxy = data["dxy"]
        vix = data["vix"]

        def _trend_3m(series):
            if len(series) < 63:
                return "flat"
            recent = series.iloc[-63:].values
            x = np.arange(len(recent))
            slope = np.polyfit(x, recent, 1)[0]
            mean_val = abs(np.mean(recent))
            if mean_val == 0:
                return "flat"
            if slope / mean_val > 0.01:
                return "up"
            elif slope / mean_val < -0.01:
                return "down"
            return "flat"

        real_trend = _trend_3m(real)
        dxy_trend = _trend_3m(dxy)
        vix_level = float(vix.iloc[-1]) if len(vix) > 0 else 18

        if vix_level > 28:
            return "risk_off"
        elif real_trend == "up" and dxy_trend == "down":
            return "reflation"
        elif real_trend == "up" and dxy_trend == "up" and vix_level > 22:
            return "stagflation_lite"
        elif dxy_trend == "down" and vix_level < 22:
            return "risk_on"
        return "transitional"

    def _assess_policy_path(self, data: dict) -> str:
        if not data or "fed_rate" not in data:
            return "unknown"

        fed = data["fed_rate"]
        if len(fed) < 126:
            return "insufficient_data"

        current = float(fed.iloc[-1])
        half_year_ago = float(fed.iloc[-126])
        change_bp = (current - half_year_ago) * 100

        if len(fed) >= 63:
            recent_change = (current - float(fed.iloc[-63])) * 100
        else:
            recent_change = change_bp

        if change_bp < -75:
            return "aggressive_easing"
        elif change_bp < -25:
            return "gradual_easing"
        elif abs(change_bp) <= 25 and abs(recent_change) <= 10:
            return "on_hold"
        elif change_bp > 50:
            return "tightening"
        return "transitional_policy"

    def _compute_macro_score(self, skill_results: list[SkillResult], regime: str, policy_path: str) -> tuple[float, Signal]:
        available = [s for s in skill_results if s.available]
        if not available:
            return 5.0, Signal.NEUTRAL

        base_score = sum(s.score for s in available) / len(available)

        regime_adj = {"risk_on": 0.5, "reflation": 0.3, "risk_off": -0.3,
                       "stagflation_lite": -0.5, "transitional": 0.0, "unknown": 0.0}
        policy_adj = {"aggressive_easing": 0.5, "gradual_easing": 0.3,
                       "on_hold": 0.0, "tightening": -0.5, "transitional_policy": 0.0,
                       "insufficient_data": 0.0, "unknown": 0.0}

        adjusted = base_score + regime_adj.get(regime, 0) + policy_adj.get(policy_path, 0)
        score = round(max(1.0, min(9.0, adjusted)), 1)
        signal = Signal.BULLISH if score >= 6 else Signal.BEARISH if score <= 4 else Signal.NEUTRAL
        return score, signal

    def _build_summary(self, skill_results: list[SkillResult], regime: str, policy_path: str,
                       score: float, signal: Signal) -> str:
        regime_names = {
            "risk_on": "Risk-On（风险偏好）", "risk_off": "Risk-Off（避险）",
            "reflation": "Reflation（再通胀）", "stagflation_lite": "类滞胀",
            "transitional": "过渡期", "unknown": "数据不足",
        }
        policy_names = {
            "aggressive_easing": "激进降息", "gradual_easing": "渐进降息",
            "on_hold": "暂停观望", "tightening": "紧缩",
            "transitional_policy": "政策过渡期", "insufficient_data": "数据不足", "unknown": "未知",
        }

        regime_cn = regime_names.get(regime, regime)
        policy_cn = policy_names.get(policy_path, policy_path)

        factors = []
        for sr in skill_results:
            if not sr.available:
                continue
            if sr.skill_id == "real_rates" and sr.signal in (Signal.BULLISH, Signal.BEARISH):
                factors.append(f"实际利率{'下行利好' if sr.signal == Signal.BULLISH else '上行施压'}")
            if sr.skill_id == "dollar" and sr.signal in (Signal.BULLISH, Signal.BEARISH):
                factors.append(f"美元{'走弱利好' if sr.signal == Signal.BULLISH else '走强利空'}")

        factor_str = "；".join(factors[:2]) if factors else "各因子多空交织"

        return (
            f"宏观面综合评分 {score}/10（{signal.value}）| "
            f"状态：{regime_cn} | 政策路径：{policy_cn} | "
            f"{factor_str}"
        )
