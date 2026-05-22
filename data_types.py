"""共享数据类型 — 所有模块统一引用。"""

from dataclasses import dataclass, field
from enum import Enum


class Signal(str, Enum):
    BULLISH = "看多"
    NEUTRAL = "中性"
    BEARISH = "看空"
    UNAVAILABLE = "不可用"


@dataclass
class SkillResult:
    skill_id: str        # e.g. "price_percentile"
    skill_name: str      # e.g. "历史价格分位"
    agent_id: str        # e.g. "technical"
    signal: Signal
    score: float         # 0-10, 5=neutral
    data: dict           # raw data fields for frontend charts
    summary: str         # one-line Chinese summary
    available: bool = True


@dataclass
class AgentResult:
    agent_id: str
    agent_name: str
    skill_results: list = field(default_factory=list)  # list[SkillResult]
    agent_signal: Signal = Signal.NEUTRAL
    agent_score: float = 5.0
    agent_summary: str = ""
    data: dict = field(default_factory=dict)  # structured metadata: regime, divergence, etc.


@dataclass
class RouteResult:
    agents_to_call: list   # ["technical", "macro", "flow", "season", "report"]
    intent: str            # timing_decision / price_level / macro_view / etc
    primary_question: str  # concise restatement


@dataclass
class SynthesisResult:
    overall_score: float
    overall_signal: Signal
    dimension_scores: dict   # {"technical": 6.5, "macro": 7.0, ...}
    key_bull_signals: list   # <= 2 items
    key_risk_signals: list   # <= 2 items
    dca_multiplier: float    # 0.7/0.85/1.0/1.1/1.2
    synthesis_text: str      # full Markdown
    agent_results: list = field(default_factory=list)
