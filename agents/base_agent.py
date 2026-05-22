"""BaseAgent — 所有分析 Agent 的抽象基类。"""

import time
import logging
from abc import ABC, abstractmethod

from data_adapter import DataAdapter
from data_types import AgentResult, Signal

logger = logging.getLogger("gold_analyzer.agent")


class BaseAgent(ABC):
    def __init__(self, adapter: DataAdapter):
        self.adapter = adapter

    @abstractmethod
    async def run(self, query: str = "") -> AgentResult:
        """执行所有下属 Skill，汇总为 AgentResult。"""
        ...

    async def run_with_timing(self, query: str = "") -> AgentResult:
        """带计时和异常保护的 run() 包装器。"""
        agent_id = getattr(self, "AGENT_ID", "unknown")
        start = time.perf_counter()
        logger.info(f"agent_start agent_id={agent_id} query_len={len(query) if query else 0}")
        try:
            result = await self.run(query)
            elapsed = round((time.perf_counter() - start) * 1000, 1)
            logger.info(f"agent_done agent_id={agent_id} score={result.agent_score} signal={result.agent_signal.value} duration_ms={elapsed}")
            result.data["_duration_ms"] = elapsed
            return result
        except Exception as e:
            elapsed = round((time.perf_counter() - start) * 1000, 1)
            logger.error(f"agent_error agent_id={agent_id} error={e} duration_ms={elapsed}", exc_info=True)
            return AgentResult(
                agent_id=agent_id,
                agent_name=getattr(self, "AGENT_NAME", "Unknown"),
                agent_signal=Signal.NEUTRAL,
                agent_score=5.0,
                agent_summary=f"Analysis failed: {str(e)[:200]}",
                data={"_error": str(e)[:200], "_duration_ms": elapsed},
            )

    @staticmethod
    def compute_agent_score(skill_results: list) -> tuple[float, Signal]:
        """从 skill_results 列表计算加权平均 score 和 signal。available=False 的 Skill 不参与。"""
        available = [s for s in skill_results if s.available]
        if not available:
            return 5.0, Signal.NEUTRAL
        score = sum(s.score for s in available) / len(available)
        if score >= 6:
            signal = Signal.BULLISH
        elif score <= 4:
            signal = Signal.BEARISH
        else:
            signal = Signal.NEUTRAL
        return round(score, 2), signal
