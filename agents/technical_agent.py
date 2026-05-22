from __future__ import annotations
"""Agent 2: 技术分析 — 预处理OHLCV数据，识别市场状态，加权综合6个技术Skill。

双路径:
- LLM路径（API key可用时）: Python取数 → ContextBuilder → Role Card → Claude → 结构化结果
- Python路径（fallback）: 市场状态判定 + 动态调权 + 加权综合
"""

import asyncio
import logging
import numpy as np

from data_adapter import DataAdapter
from agents.base_agent import BaseAgent
from data_types import AgentResult, SkillResult, Signal
from skills.price import (
    calc_price_percentile, calc_ma_structure, calc_momentum,
    calc_volatility, detect_candlestick_patterns, calc_support_resistance,
)
from context_builders import build_technical_context
from role_cards import TECHNICAL_ANALYST_CARD
from llm_skill_harness import run_llm_skill, LLMSkillSpec

logger = logging.getLogger("gold_analyzer.agent.technical")


class TechnicalAgent(BaseAgent):
    AGENT_ID = "technical"
    AGENT_NAME = "技术分析Agent"

    REGIME_WEIGHTS = {
        "trending_up": {
            "price_percentile": 0.10, "ma_structure": 0.25, "momentum": 0.25,
            "candlestick": 0.20, "support_resistance": 0.15, "volatility": 0.05,
        },
        "trending_down": {
            "price_percentile": 0.15, "ma_structure": 0.20, "momentum": 0.20,
            "candlestick": 0.15, "support_resistance": 0.25, "volatility": 0.05,
        },
        "ranging": {
            "price_percentile": 0.25, "ma_structure": 0.10, "momentum": 0.15,
            "candlestick": 0.15, "support_resistance": 0.30, "volatility": 0.05,
        },
        "volatile": {
            "price_percentile": 0.10, "ma_structure": 0.15, "momentum": 0.15,
            "candlestick": 0.25, "support_resistance": 0.10, "volatility": 0.25,
        },
    }

    async def run(self, query: str = "") -> AgentResult:
        loop = asyncio.get_event_loop()

        # 1. 获取数据 + 判定市场状态
        df_5y = await loop.run_in_executor(None, self.adapter.get_gold_daily, 5)
        df_1y = df_5y.iloc[-252:] if len(df_5y) > 252 else df_5y
        regime = await loop.run_in_executor(None, self._detect_regime, df_1y)

        # 2. 并发执行全部Skill（获取原始数据）
        skill_fns = [
            calc_price_percentile, calc_ma_structure, calc_momentum,
            calc_volatility, detect_candlestick_patterns, calc_support_resistance,
        ]
        tasks = [loop.run_in_executor(None, fn, self.adapter) for fn in skill_fns]
        skill_results: list[SkillResult] = list(await asyncio.gather(*tasks))

        # 3. 尝试LLM路径
        llm_result = await loop.run_in_executor(None, self._try_llm_path)
        if llm_result is not None:
            score, signal, summary, llm_data = llm_result
            # LLM可能返回更准确的regime判定
            if llm_data.get("market_regime"):
                regime = llm_data["market_regime"]
            return AgentResult(
                agent_id=self.AGENT_ID,
                agent_name=self.AGENT_NAME,
                skill_results=skill_results,
                agent_signal=signal,
                agent_score=score,
                agent_summary=summary,
                data={"regime": regime, "llm_scored": True, **llm_data},
            )

        # 4. Python fallback：按市场状态加权计算
        score, signal = self._compute_weighted_score(skill_results, regime)
        summary = self._build_summary(skill_results, regime, score, signal)

        return AgentResult(
            agent_id=self.AGENT_ID,
            agent_name=self.AGENT_NAME,
            skill_results=skill_results,
            agent_signal=signal,
            agent_score=score,
            agent_summary=summary,
            data={"regime": regime, "llm_scored": False},
        )

    def _try_llm_path(self) -> tuple | None:
        """尝试LLM路径。成功返回(score, signal, summary, data)，失败返回None。"""
        try:
            context, _ = build_technical_context(self.adapter)
            spec = LLMSkillSpec(
                skill_id="technical",
                skill_name="技术分析",
                agent_id="technical",
                role_card=TECHNICAL_ANALYST_CARD,
                max_tokens=1536,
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
                    "dca_multiplier": data.get("dca_multiplier", 1.0),
                    "key_bull_signals": data.get("key_bull_signals", []),
                    "key_bear_signals": data.get("key_bear_signals", []),
                    "market_regime": data.get("market_regime", ""),
                    "conflict_note": data.get("conflict_note", ""),
                },
            )
        except Exception as e:
            logger.warning(f"technical_llm_path_failed: {e}")
            return None

    def _detect_regime(self, df_1y) -> str:
        closes = df_1y["close"]
        ema20 = closes.ewm(span=20, adjust=False).mean()
        ema60 = closes.ewm(span=60, adjust=False).mean()
        ema120 = closes.ewm(span=120, adjust=False).mean() if len(closes) >= 120 else ema60

        if ema20.iloc[-1] > ema60.iloc[-1] > ema120.iloc[-1]:
            trend_dir = "up"
        elif ema20.iloc[-1] < ema60.iloc[-1] < ema120.iloc[-1]:
            trend_dir = "down"
        else:
            trend_dir = "mixed"

        log_ret = np.log(closes / closes.shift(1)).dropna()
        vol_20d = float(log_ret.rolling(20).std().iloc[-1])
        vol_60d_median = float(log_ret.rolling(20).std().iloc[-60:].median()) if len(log_ret) >= 60 else vol_20d
        is_high_vol = vol_20d > vol_60d_median * 1.5 if vol_60d_median > 0 else False

        emas = [ema20.iloc[-1], ema60.iloc[-1], ema120.iloc[-1]]
        dispersion = max(emas) / min(emas) - 1 if min(emas) > 0 else 0

        if is_high_vol:
            return "volatile"
        elif dispersion < 0.02:
            return "ranging"
        elif trend_dir == "up":
            return "trending_up"
        elif trend_dir == "down":
            return "trending_down"
        return "ranging"

    def _compute_weighted_score(self, skill_results: list[SkillResult], regime: str) -> tuple[float, Signal]:
        weights = self.REGIME_WEIGHTS.get(regime, self.REGIME_WEIGHTS["ranging"])
        available = [s for s in skill_results if s.available]
        if not available:
            return 5.0, Signal.NEUTRAL

        weighted_sum = 0.0
        total_weight = 0.0
        for sr in available:
            w = weights.get(sr.skill_id, 0.15)
            weighted_sum += sr.score * w
            total_weight += w

        score = round(weighted_sum / total_weight, 1) if total_weight > 0 else 5.0
        signal = Signal.BULLISH if score >= 6 else Signal.BEARISH if score <= 4 else Signal.NEUTRAL
        return score, signal

    def _build_summary(self, skill_results: list[SkillResult], regime: str, score: float, signal: Signal) -> str:
        regime_names = {
            "trending_up": "趋势上行", "trending_down": "趋势下行",
            "ranging": "区间震荡", "volatile": "高波动",
        }
        regime_cn = regime_names.get(regime, regime)
        available = [s for s in skill_results if s.available]
        if not available:
            return f"技术面综合评分 {score}/10（{signal.value}），当前市场状态：{regime_cn}"

        strongest = max(available, key=lambda s: s.score)
        weakest = min(available, key=lambda s: s.score)
        return (
            f"技术面综合评分 {score}/10（{signal.value}），市场状态：{regime_cn} | "
            f"最强信号：{strongest.skill_name}({strongest.score}) | "
            f"最弱信号：{weakest.skill_name}({weakest.score})"
        )
