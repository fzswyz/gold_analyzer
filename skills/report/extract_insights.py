from __future__ import annotations
"""
Skill 19: 观点提取 — 调用 Claude API 从研报文本提取机构多空观点和价格目标。

输入:
    report_id   : 研报唯一标识
    text        : 研报全文（来自 parse_pdf 的 raw_text）
    source_hint : 可选，从文件名或元数据预判的机构名，帮助Claude校准

输出 dict 字段:
    report_id / source / price_target_6m / price_target_12m /
    overall_view / key_bull_factors / key_risk_factors / summary

注意: 文本超过 MAX_TEXT_CHARS 时截取前段（研报核心观点通常在摘要和前半部分）
"""

import json
import re
import anthropic
from config import ANTHROPIC_API_KEY, CLAUDE_MODEL

MAX_TEXT_CHARS = 8000   # 约4000个中文字符，覆盖研报核心部分

EXTRACT_SYSTEM_PROMPT = """
你是专业的黄金市场研究报告分析师。从用户提供的研报文本中提取关键信息。

严格按以下 JSON 格式返回，不输出任何其他内容：
{
  "source": "发布机构名称（如高盛、中信证券、摩根大通，无法识别填'未知机构'）",
  "price_target_6m": 数字或null（6个月黄金目标价，单位USD/oz，无明确目标填null）,
  "price_target_12m": 数字或null（12个月目标价，单位USD/oz，无明确目标填null）,
  "overall_view": "看多/中性/看空（综合全文立场，三选一）",
  "key_bull_factors": ["支撑上涨的核心逻辑，最多3条，每条15字以内"],
  "key_risk_factors": ["主要下行风险，最多3条，每条15字以内"],
  "summary": "60字以内，一句话概括机构对黄金的核心判断"
}

提取规则：
- overall_view：看涨/bullish/上调 → 看多；看跌/bearish/下调 → 看空；中立/neutral → 中性
- price_target：只取明确数字，如给出区间取中值，未提及则 null
- 价格目标单位统一为 USD/oz，若原文是人民币/克请换算（1g ≈ 32.15oz，除以32.15再乘汇率）
- key_bull_factors / key_risk_factors 用中文，简洁
- 只返回 JSON，不加任何前缀、解释或代码块标记
"""


def _parse_price_target(val) -> float | None:
    """解析价格目标，做合理性校验（黄金价格应在500-15000 USD/oz之间）"""
    if val is None:
        return None
    try:
        price = float(val)
        return round(price, 1) if 500 <= price <= 15000 else None
    except (ValueError, TypeError):
        return None


def _safe_list(val, max_items: int = 3) -> list[str]:
    """确保返回字符串列表，最多max_items条"""
    if not isinstance(val, list):
        return []
    return [str(item) for item in val if item][:max_items]


def extract_insights(
    report_id: str,
    text: str,
    source_hint: str = "",
) -> dict:
    """
    调用 Claude API 提取研报观点。
    source_hint：从 parse_pdf 元数据或文件名预判的机构名，作为辅助提示。
    """
    default = {
        "report_id":        report_id,
        "source":           source_hint or "未知机构",
        "price_target_6m":  None,
        "price_target_12m": None,
        "overall_view":     "中性",
        "key_bull_factors": [],
        "key_risk_factors": [],
        "summary":          "",
        "extraction_ok":    False,
    }

    # 文本为空则直接返回
    if not text or not text.strip():
        default["summary"] = "研报文本为空，无法提取观点"
        return default

    # 截取前段文本，超出部分不送入（节省token，研报摘要/结论在前半）
    truncated = text[:MAX_TEXT_CHARS]
    if len(text) > MAX_TEXT_CHARS:
        truncated += "\n\n[注：文本已截断，以上为前段内容]"

    # 构造 user prompt，附上机构提示
    hint_line = f"机构提示（供参考）：{source_hint}\n\n" if source_hint else ""
    user_prompt = f"{hint_line}请从以下研报文本提取信息：\n\n{truncated}"

    try:
        client   = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=600,
            system=EXTRACT_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )

        raw = response.content[0].text.strip()

        # 从Claude输出中提取JSON（防止偶发的前缀文字）
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if not match:
            raise ValueError(f"Claude未返回有效JSON，原始输出：{raw[:200]}")

        data = json.loads(match.group())

        # 字段校验与清洗
        overall_view = data.get("overall_view", "中性")
        if overall_view not in ("看多", "中性", "看空"):
            overall_view = "中性"

        return {
            "report_id":        report_id,
            "source":           str(data.get("source") or source_hint or "未知机构").strip(),
            "price_target_6m":  _parse_price_target(data.get("price_target_6m")),
            "price_target_12m": _parse_price_target(data.get("price_target_12m")),
            "overall_view":     overall_view,
            "key_bull_factors": _safe_list(data.get("key_bull_factors")),
            "key_risk_factors": _safe_list(data.get("key_risk_factors")),
            "summary":          str(data.get("summary", ""))[:200].strip(),
            "extraction_ok":    True,
        }

    except json.JSONDecodeError as e:
        default["summary"] = f"JSON解析失败：{e}"
        return default
    except anthropic.APIError as e:
        default["summary"] = f"Claude API调用失败：{e}"
        return default
    except Exception as e:
        default["summary"] = f"观点提取异常：{e}"
        return default