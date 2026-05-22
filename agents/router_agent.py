"""Agent 1: 路由 — 意图识别与模块调度。支持 Claude / DeepSeek 双后端。"""

import json
import logging
import re

from llm_client import chat_async, is_available
from data_types import RouteResult

logger = logging.getLogger("gold_analyzer.router")

ROUTER_SYSTEM_PROMPT = """你是黄金分析系统的路由模块。根据用户问题，判断需要调用哪些分析模块。

可用模块：
- technical：价格技术分析（分位、均线、动量、波动率、K线形态、支撑压力）
- macro：宏观因子（实际利率、美元、美联储政策、VIX）
- flow：资金流向（CFTC持仓、ETF资金、SGE溢价、矿业股、央行购金）
- season：季节统计（月度胜率、FOMC事件统计）
- report：研报检索（机构观点、价格目标）

路由规则（严格遵守）：
- 含"贵不贵""价格""分位""便不便宜" → technical
- 含"趋势""时机""该不该""值不值" → technical + macro + flow
- 含"机构""持仓""资金""ETF""COT" → flow
- 含"利率""美元""美联储""宏观""通胀" → macro
- 含"季节""这个月""历史规律""节假日" → season
- 含"研报""机构怎么看""目标价""高盛""中信" → report
- 综合性问题或无法归类 → 全部模块

只返回 JSON，格式：
{"agents": ["technical", "macro"], "intent": "price_level", "question": "当前金价估值水平"}

intent 枚举：timing_decision / price_level / macro_view / flow_analysis / seasonality / report_query / general"""


class RouterAgent:

    async def route(self, user_message: str) -> RouteResult:
        if is_available():
            try:
                return await self._route_with_llm(user_message)
            except Exception:
                logger.warning("LLM routing failed, falling back to keyword routing", exc_info=True)
        return self._route_with_keywords(user_message)

    async def _route_with_llm(self, user_message: str) -> RouteResult:
        import asyncio

        text = await asyncio.wait_for(
            chat_async(
                system_prompt=ROUTER_SYSTEM_PROMPT,
                user_message=user_message,
                max_tokens=256,
            ),
            timeout=20.0,
        )
        m = re.search(r"\{[^}]*\}", text)
        if m:
            d = json.loads(m.group())
            return RouteResult(
                agents_to_call=d.get("agents", ["technical", "macro", "flow", "season"]),
                intent=d.get("intent", "general"),
                primary_question=d.get("question", user_message),
            )
        raise ValueError(f"Could not parse JSON from LLM response: {text[:100]}")

    def _route_with_keywords(self, msg: str) -> RouteResult:
        m = msg.lower()
        agents = set()

        if any(k in m for k in ["研报", "机构怎么看", "目标价", "高盛", "中信", "报告"]):
            agents.add("report")
        if any(k in m for k in ["贵", "价格", "分位", "便宜", "技术", "趋势", "支撑", "压力",
                                 "均线", "rsi", "macd", "布林", "波动", "k线", "形态"]):
            agents.add("technical")
        if any(k in m for k in ["利率", "美元", "美联储", "加息", "降息", "宏观", "vix",
                                 "恐慌", "cpi", "通胀", "实际利率"]):
            agents.add("macro")
        if any(k in m for k in ["机构", "仓位", "资金", "cftc", "持仓", "etf", "溢价",
                                 "矿业", "gdx", "流入", "流出", "央行购金"]):
            agents.add("flow")
        if any(k in m for k in ["季节", "月份", "历史规律", "fomc", "事件"]):
            agents.add("season")

        comprehensive = ["该不该", "值不值得", "怎么样", "怎么看", "分析", "全面", "综合", "买", "卖", "建议"]
        if any(k in m for k in comprehensive) and not agents:
            agents = {"technical", "macro", "flow", "season"}
        if not agents:
            agents = {"technical", "macro", "flow", "season"}

        agents_list = sorted(agents)
        if len(agents_list) >= 4:
            intent = "timing_decision"
        elif agents_list == ["technical"]:
            intent = "price_level"
        elif "report" in agents_list:
            intent = "report_query"
        elif "season" in agents_list:
            intent = "seasonality"
        elif "macro" in agents_list and len(agents_list) <= 2:
            intent = "macro_view"
        elif "flow" in agents_list and len(agents_list) <= 2:
            intent = "flow_analysis"
        else:
            intent = "general"

        return RouteResult(
            agents_to_call=agents_list,
            intent=intent,
            primary_question=msg,
        )
