from __future__ import annotations
"""多 Agent 并发调度器 — 路由 → 并发执行 Agent → 综合决策。"""

import asyncio
import logging
import re
from dataclasses import asdict

from data_adapter import DataAdapter
from agents.router_agent import RouterAgent
from agents.technical_agent import TechnicalAgent
from agents.macro_agent import MacroAgent
from agents.flow_agent import FlowAgent
from agents.season_agent import SeasonAgent
from agents.report_agent import ReportAgent
from agents.synthesis_agent import SynthesisAgent
from data_types import AgentResult

logger = logging.getLogger("gold_analyzer.orchestrator")

AGENT_MAP = {
    "technical": TechnicalAgent,
    "macro": MacroAgent,
    "flow": FlowAgent,
    "season": SeasonAgent,
    "report": ReportAgent,
}


def _serialize(obj):
    """递归将 dataclass/Enum 转为可 JSON 序列化的 dict/str。"""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _serialize(v) for k, v in asdict(obj).items()}
    if isinstance(obj, list):
        return [_serialize(i) for i in obj]
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if hasattr(obj, "value"):
        return obj.value
    return obj


class Orchestrator:
    def __init__(self):
        self.adapter = DataAdapter()
        self.router = RouterAgent()
        self.synthesis = SynthesisAgent()
        self._agents: dict[str, object] = {
            k: v(self.adapter) for k, v in AGENT_MAP.items()
        }
        self._conversation_history: list[dict] = []
        self._max_history_rounds = 3

    def _add_to_history(self, user_message: str, syn_result) -> None:
        """存储一轮对话摘要，保留最近 N 轮。"""
        snippet = syn_result.synthesis_text[:500] if syn_result.synthesis_text else ""
        self._conversation_history.append({
            "user": user_message[:200],
            "overall_signal": syn_result.overall_signal.value,
            "overall_score": syn_result.overall_score,
            "summary_snippet": snippet,
        })
        if len(self._conversation_history) > self._max_history_rounds:
            self._conversation_history = self._conversation_history[-self._max_history_rounds:]

    def _get_history_context(self) -> str:
        """格式化历史对话供 Claude 上下文注入。"""
        if not self._conversation_history:
            return ""
        lines = ["## 历史对话摘要"]
        for i, h in enumerate(self._conversation_history, 1):
            lines.append(
                f"第{i}轮 - 用户: {h['user']} | "
                f"信号: {h['overall_signal']}({h['overall_score']}/10) | "
                f"摘要: {h['summary_snippet'][:200]}"
            )
        return "\n".join(lines)

    # ── Compliance filter ──────────────────────────────────────────────

    _COMPLIANCE_PATTERNS = [
        (r"建议买入|建议卖出|建议持有|推荐买入|推荐卖出", "[合规替换: 市场信号参考]"),
        (r"一定会涨|必然会涨|一定涨|必然涨|只涨不跌|稳涨", "[合规替换: 历史规律显示]"),
        (r"一定会跌|必然会跌|一定跌|必然跌|只跌不涨", "[合规替换: 历史规律显示]"),
        (r"\d{3,4}\s*元/克|目标价\s*\d{3,4}|看到\s*\d{3,4}", "[合规替换: 价格参考区间]"),
        (r"现在是买入时机|现在是卖出时机|赶紧买入|赶紧卖出|抄底|逃顶", "[合规替换: 市场状态参考]"),
        (r"稳赚|包赚|零风险|无风险|保本", "[合规替换: 收益参考]"),
    ]

    def _compliance_filter(self, text: str) -> tuple[str, list[str]]:
        """扫描并替换违规表述。返回(过滤后文本, 违规记录)。"""
        violations = []
        filtered = text
        for pattern, replacement in self._COMPLIANCE_PATTERNS:
            matches = re.findall(pattern, filtered)
            if matches:
                for m in matches:
                    violations.append(f"合规过滤: '{m}' → {replacement}")
                filtered = re.sub(pattern, replacement, filtered)
        if violations:
            logger.warning(f"Compliance violations: {violations}")
        return filtered, violations

    async def run_stream(self, user_message: str, history: list = None):
        """
        完整调度流程，yield (event_name, data_dict) 元组。

        SSE 事件序列：
        - routing       → RouteResult
        - agent_start   → {"agent_id": str}
        - agent_done    → AgentResult（含所有 SkillResult）
        - synthesis_start → {}
        - synthesis_chunk → {"text": str}
        - done          → SynthesisResult（不含 synthesis_text）
        """
        # Step 1: 路由
        logger.info(f"routing_start user_msg_len={len(user_message)}")
        route = await self.router.route(user_message)
        logger.info(f"routing_done agents={route.agents_to_call} intent={route.intent}")
        yield ("routing", _serialize(route))

        # Step 2: 并发执行选中的 Agent
        tasks = {}
        for aid in route.agents_to_call:
            if aid in self._agents:
                tasks[aid] = self._agents[aid].run_with_timing(user_message)

        agent_results: list[AgentResult] = []
        for aid, coro in tasks.items():
            logger.info(f"agent_start agent_id={aid}")
            yield ("agent_start", {"agent_id": aid, "agent_name": AGENT_MAP[aid].AGENT_NAME})
            try:
                result = await coro
            except Exception as e:
                logger.error(f"agent_error agent_id={aid} error={e}", exc_info=True)
                result = AgentResult(
                    agent_id=aid,
                    agent_name=AGENT_MAP[aid].AGENT_NAME,
                    agent_signal=__import__("data_types").Signal.NEUTRAL,
                    agent_score=5.0,
                    agent_summary=f"Agent execution error: {str(e)[:200]}",
                )
            agent_results.append(result)
            logger.info(f"agent_done agent_id={aid} score={result.agent_score}")
            yield ("agent_done", _serialize(result))

        # Step 3: 综合决策（流式）
        logger.info(f"synthesis_start agent_count={len(agent_results)}")
        yield ("synthesis_start", {})
        history_context = self._get_history_context()
        async for chunk in self.synthesis.synthesize_stream(user_message, agent_results,
                                                             history_context=history_context):
            yield ("synthesis_chunk", {"text": chunk})

        # Step 4: 完成，附带结构化 SynthesisResult
        syn_result = self.synthesis.build_synthesis_result(user_message, agent_results,
                                                            history_context=history_context)
        # 合规过滤
        filtered_text, violations = self._compliance_filter(syn_result.synthesis_text)
        if violations:
            syn_result.synthesis_text = filtered_text
        self._add_to_history(user_message, syn_result)
        logger.info(f"done overall_score={syn_result.overall_score} signal={syn_result.overall_signal.value}")
        yield ("done", _serialize(syn_result))

    async def run_all_agents(self) -> list[AgentResult]:
        """并发运行全部 Agent（用于 dashboard 初始加载）。"""
        agents = ["technical", "macro", "flow", "season"]
        tasks = [self._agents[a].run_with_timing("") for a in agents]
        return list(await asyncio.gather(*tasks))

    async def ingest_report(self, file_path: str, source: str = "", date: str = "") -> dict:
        """上传研报处理流程。"""
        if "report" in self._agents:
            return await self._agents["report"].ingest(file_path, source, date)
        raise RuntimeError("ReportAgent not available")
