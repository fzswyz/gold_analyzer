from __future__ import annotations
"""Agent 7: 综合决策 — 加权评分、信号仲裁、流式输出（LLM API + 本地 fallback）。"""

import json
import logging
import re

from config import SYNTHESIS_WEIGHTS, SIGNAL_PRIORITY
from llm_client import chat_stream_async, is_available
from data_types import AgentResult, SkillResult, Signal, SynthesisResult

logger = logging.getLogger("gold_analyzer.synthesis")

FORECAST_REPORT_HARNESS = """
## Forecast Report Harness

When the user asks for a next-session, Monday, weekly, AU/SHFE, COMEX, spot-gold, or gold-price forecast, the Markdown report must use this seven-section Chinese structure:

1. `一、近期走势回顾`: include an OHLCV table when rows are available. Columns: 日期、星期、收盘、涨跌、最高、最低、振幅、成交量. Summarize volume, premium/discount, candlestick compression, and cross-market confirmation.
2. `二、技术指标矩阵`: include 价格、RSI(14)、MACD柱、Stoch K/D、布林位置、20日均量, plus ATR、MA5、MA10、MA20、MA60、周跌幅 when available.
3. `三、关键结构变化`: numbered subsections for MA5/MA10/MA20争夺、K线形态与缩量、MACD动量、Stoch交叉、周线/短周期结构.
4. `四、宏观/资金面`: table for DXY、VIX、GDX、GLD、COMEX GC、USD/CNY、SGE/SHFE升贴水 when available, and list invalidation variables.
5. `五、季节性因素`: state the seasonal window, historical tendency, synthesis weight, and whether it can override the main signal.
6. `六、路径推演`: provide Path A/B/C with probabilities totaling about 100%; each path must include 前提、触发、逻辑、目标/区间、日内节奏、确认条件.
7. `七、核心判断`: main倾向, core range, strong/weak boundary, key-level table, and early-session observation checklist.

Constraints: use concise Chinese Markdown; prices are analytical reference ranges, not deterministic targets; avoid 建议买入/卖出/持有、抄底、逃顶、一定、必然; end with `以上内容仅为市场数据统计分析，不构成任何投资建议。历史数据不代表未来表现。`
"""

SYNTHESIS_SYSTEM_PROMPT = """你是京东金融积存金产品的智能市场分析助手。

## 分析原则（严格遵守）

1. **先论风险再下结论**：每个分析段落必须先列出风险因素，再给出综合判断。禁止只谈利好不谈风险。
2. **权重顺序**：描述各维度时严格按 宏观=技术(各30%) > 资金(25%) > 季节(15%) 的权重顺序。
3. **数据引用**：收到各Agent的结构化数据后，优先引用其中的市场状态、宏观状态、背离信号、政策路径等字段。

## 各维度可用结构化字段（当Agent提供时引用）
- 技术面 data.regime: trending_up / trending_down / ranging / volatile
- 宏观面 data.macro_regime: risk_on / risk_off / reflation / stagflation_lite / transitional
- 宏观面 data.policy_path: aggressive_easing / gradual_easing / on_hold / tightening
- 资金面 data.divergence_type: bullish_divergence / bearish_divergence / no_divergence
- 资金面 data.flow_direction: 资金全面流入 / 资金温和流入 / 资金小幅流出 / 资金明显流出
- 季节面 data.cn_label: 春节备货旺季 / 五一婚庆旺季 / 国庆消费旺季 等

## 信号冲突仲裁
- 宏观 vs 技术冲突：以宏观信号为准，在报告中明确说明原因
- 资金 vs 技术冲突：以资金流向为准
- 季节性仅作参考，不推翻主信号

## 输出格式（严格遵守）

你必须先输出一个 JSON 块，然后输出 Markdown 报告。两者用 `---` 分隔行分隔。

JSON 格式（请根据实际数据填充）：
{"dimension_scores": {"technical": 6.0, "macro": 7.0, "flow": 5.5, "season": 5.0}, "overall_score": 6.3, "overall_signal": "偏多", "key_bull_signals": ["实际利率下行利好黄金", "央行持续购金支撑"], "key_risk_signals": ["美元短期走强施压", "价格-资金背离预警"], "dca_multiplier": 1.0}

Markdown 报告格式：
第1行：**综合信号：X/10（偏多/中性/偏空）**
第2行：技术面 X/10 | 宏观面 X/10 | 资金面 X/10 | 季节性 X/10
空行
正文 3-4 段：
1) 核心支撑信号（列举2-3条具体信号）
2) 主要风险因素（列举2-3条需要关注的风险点）
3) 积存节奏参考（基于 dca_multiplier 给出合理建议）

结尾固定行（不可省略）：
---
*以上内容仅为市场数据统计分析，不构成任何投资建议。历史数据不代表未来表现。*

## 严格禁止
- "建议买入""建议卖出""建议持有"等投资建议用语
- "一定涨""必然跌""只涨不跌""稳涨"等确定性断言
- 具体价格点位预测（如"到XXX元/克""目标价XXX"）
- "现在是买入/卖出时机""抄底""逃顶"等择时用语
"""


class SynthesisAgent:

    def _is_forecast_query(self, user_query: str) -> bool:
        keywords = (
            "预测", "走势", "明天", "周一", "下周", "下个交易日",
            "AU", "au", "SHFE", "COMEX", "金价", "黄金期货",
        )
        return any(k in (user_query or "") for k in keywords)

    def compute_weighted_score(self, agent_results: list[AgentResult]) -> tuple[float, dict, Signal]:
        """按 SYNTHESIS_WEIGHTS 计算加权总分和各维度分数。"""
        dim_scores = {}
        weighted_sum = 0.0
        total_weight = 0.0

        for ar in agent_results:
            w = SYNTHESIS_WEIGHTS.get(ar.agent_id, 0.0)
            if w > 0:
                dim_scores[ar.agent_id] = ar.agent_score
                weighted_sum += ar.agent_score * w
                total_weight += w

        if total_weight > 0:
            overall = round(weighted_sum / total_weight, 1)
        else:
            overall = 5.0

        if overall >= 6.5:
            sig = Signal.BULLISH
        elif overall <= 3.5:
            sig = Signal.BEARISH
        else:
            sig = Signal.NEUTRAL

        return overall, dim_scores, sig

    def get_dca_multiplier(self, agent_results: list[AgentResult], overall_score: float = None) -> float:
        """两阶段 DCA 倍数：波动率基准 + 综合评分覆盖。"""
        from config import DCA_SCORE_THRESHOLDS

        vol_dca = 1.0
        for ar in agent_results:
            if ar.agent_id == "technical":
                for sr in ar.skill_results:
                    if sr.skill_id == "volatility" and sr.available:
                        vol_dca = sr.data.get("dca_multiplier", 1.0)

        if overall_score is not None:
            t = DCA_SCORE_THRESHOLDS
            if overall_score >= t["accelerated"]:
                score_dca = 1.2
            elif overall_score >= t["standard"]:
                score_dca = 1.0
            elif overall_score >= t["cautious"]:
                score_dca = 0.85
            else:
                score_dca = 0.7
            return round((vol_dca + score_dca) / 2, 2)

        return vol_dca

    def collect_extremes(self, agent_results: list[AgentResult]) -> tuple[list[str], list[str]]:
        bulls, bears = [], []
        for ar in agent_results:
            for sr in ar.skill_results:
                if not sr.available:
                    continue
                if sr.signal == Signal.BULLISH:
                    bulls.append(sr.summary)
                elif sr.signal == Signal.BEARISH:
                    bears.append(sr.summary)
        return bulls[:2], bears[:2]

    # ── Claude context builder ──────────────────────────────────────────

    def _build_agent_context(self, agent_results: list[AgentResult]) -> str:
        """构建传给 Claude 的完整上下文，包含结构化 data 字段。"""
        parts = ["# 各维度分析数据\n"]
        for ar in agent_results:
            parts.append(f"## {ar.agent_name} ({ar.agent_id})")
            parts.append(f"Agent评分: {ar.agent_score}/10 ({ar.agent_signal.value})")
            if ar.data:
                parts.append(f"结构化数据: {json.dumps(ar.data, ensure_ascii=False)}")
            parts.append(f"摘要: {ar.agent_summary}")
            for sr in ar.skill_results:
                status = "可用" if sr.available else "不可用"
                parts.append(f"  - {sr.skill_name}({sr.skill_id}): {sr.score}/10 [{status}] {sr.summary}")
            parts.append("")
        return "\n".join(parts)

    def _parse_json_response(self, text: str) -> dict | None:
        """从 Claude 响应中提取 JSON 块。出错返回 None。"""
        if not text:
            return None
        # 尝试匹配第一个完整 JSON 对象
        m = re.search(r'\{[^{}]*\}', text)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
        # 回退：尝试解析整个文本
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None

    # ── Fallback 本地合成 ──────────────────────────────────────────────

    def _format_fallback(self, agent_results: list[AgentResult]) -> str:
        """本地合成（无需 Claude API）。"""
        overall, dim_scores, signal = self.compute_weighted_score(agent_results)
        bulls, bears = self.collect_extremes(agent_results)
        dca = self.get_dca_multiplier(agent_results, overall_score=overall)

        dim_strs = []
        for aid in ["technical", "macro", "flow", "season"]:
            score = dim_scores.get(aid)
            names = {"technical": "技术面", "macro": "宏观面", "flow": "资金面", "season": "季节性"}
            dim_strs.append(f"{names[aid]} {score}/10" if score is not None else f"{names[aid]} N/A")

        lines = [
            f"## 综合信号：{overall}/10（{signal.value}）\n",
            f"{' | '.join(dim_strs)}\n",
            f"### 各维度分析\n",
        ]

        # 先风险再支撑
        if bears:
            lines.append("#### 主要风险点\n")
            for b in bears:
                lines.append(f"- {b}\n")
        if bulls:
            lines.append("\n#### 主要支撑信号\n")
            for b in bulls:
                lines.append(f"- {b}\n")

        for ar in agent_results:
            lines.append(f"\n**{ar.agent_name}** ({ar.agent_score}/10)")
            # 附加结构化数据
            if ar.data.get("regime"):
                regime_cn = {"trending_up": "趋势上行", "trending_down": "趋势下行",
                             "ranging": "区间震荡", "volatile": "高波动"}
                lines.append(f" 市场状态：{regime_cn.get(ar.data['regime'], ar.data['regime'])}")
            if ar.data.get("macro_regime"):
                regime_cn = {"risk_on": "Risk-On", "risk_off": "Risk-Off",
                             "reflation": "Reflation", "stagflation_lite": "类滞胀", "transitional": "过渡期"}
                lines.append(f" 宏观状态：{regime_cn.get(ar.data['macro_regime'], ar.data['macro_regime'])}")
            if ar.data.get("divergence_type") and ar.data["divergence_type"] != "no_divergence":
                lines.append(f" 背离预警：{ar.data.get('divergence_detail', '')}")
            for sr in ar.skill_results:
                if sr.available:
                    lines.append(f"  - {sr.summary}")
                else:
                    lines.append(f"  - {sr.skill_name}：数据不可用")

        dca_text = "加速定投" if dca > 1 else "放缓定投" if dca < 1 else "正常节奏"
        lines.append(f"\n### 积存节奏参考\n")
        lines.append(f"当前定投建议：**{dca_text}**（系数 {dca}）。\n")

        lines.append("\n---\n*以上内容仅为市场数据统计分析，不构成任何投资建议。历史数据不代表未来表现。*\n")
        return "\n".join(lines)

    # ── 流式合成（Claude API + 本地 fallback）──────────────────────

    async def synthesize_stream(self, user_query: str, agent_results: list[AgentResult],
                                 history_context: str = ""):
        """流式输出。优先 Claude API；失败或未配置时用本地 fallback。"""
        context = self._build_agent_context(agent_results)
        if history_context:
            context = history_context + "\n\n" + context

        system_prompt = SYNTHESIS_SYSTEM_PROMPT
        if self._is_forecast_query(user_query):
            system_prompt = SYNTHESIS_SYSTEM_PROMPT + "\n\n" + FORECAST_REPORT_HARNESS

        if is_available():
            try:
                logger.info("synthesis_llm_start")
                full_text = ""
                async for chunk in chat_stream_async(
                    system_prompt=system_prompt,
                    user_message=f"用户问题：{user_query}\n\n{context}",
                    max_tokens=4096 if self._is_forecast_query(user_query) else 2048,
                ):
                    full_text += chunk
                    yield chunk
                logger.info(f"synthesis_llm_done text_len={len(full_text)}")
                self._last_claude_text = full_text
                return
            except Exception as e:
                logger.warning(f"synthesis_llm_failed: {e}, falling back to local")

        # 本地 fallback
        text = self._format_fallback(agent_results)
        self._last_claude_text = text
        for para in text.split("\n"):
            if para.strip():
                yield para + "\n"

    # ── 结构化结果构建 ─────────────────────────────────────────────────

    def build_synthesis_result(self, user_query: str, agent_results: list[AgentResult],
                                history_context: str = "") -> SynthesisResult:
        overall, dim_scores, signal = self.compute_weighted_score(agent_results)
        dca = self.get_dca_multiplier(agent_results, overall_score=overall)

        # 尝试从 Claude 响应解析 JSON（优先结构化字段）
        claude_text = getattr(self, "_last_claude_text", "")
        parsed = self._parse_json_response(claude_text) if claude_text else None

        if parsed:
            # 以 Claude JSON 为准，本地计算作 fallback
            dim_scores = parsed.get("dimension_scores", dim_scores)
            overall = parsed.get("overall_score", overall)
            signal_str = parsed.get("overall_signal", signal.value)
            if "看多" in str(signal_str) or "BULLISH" in str(signal_str):
                signal = Signal.BULLISH
            elif "看空" in str(signal_str) or "BEARISH" in str(signal_str):
                signal = Signal.BEARISH
            else:
                signal = Signal.NEUTRAL
            bulls = parsed.get("key_bull_signals", [])[:2]
            bears = parsed.get("key_risk_signals", [])[:2]
            dca = parsed.get("dca_multiplier", dca)
        else:
            bulls, bears = self.collect_extremes(agent_results)

        text = claude_text or self._format_fallback(agent_results)

        return SynthesisResult(
            overall_score=overall,
            overall_signal=signal,
            dimension_scores=dim_scores,
            key_bull_signals=bulls,
            key_risk_signals=bears,
            dca_multiplier=dca,
            synthesis_text=text,
            agent_results=agent_results,
        )
