"""
LLM Skill 执行框架 — 所有 LLM-based skill 共用此 harness。

架构：Python取数+格式化 → Role Card → LLM API → JSON解析 → SkillResult
当 API 不可用时自动 fallback 到 Python 规则打分。

支持 DeepSeek 和 Anthropic Claude 双后端，由 config.LLM_PROVIDER 控制。
"""

import json
import logging
import re
from dataclasses import dataclass

from llm_client import chat_sync, is_available, LengthExceededError
from data_types import SkillResult, Signal

logger = logging.getLogger("gold_analyzer.llm_skill")


@dataclass
class LLMSkillSpec:
    skill_id: str
    skill_name: str
    agent_id: str
    role_card: str          # system prompt（角色卡）
    max_tokens: int = 1024


def run_llm_skill(spec: LLMSkillSpec, context: str, retries: int = 2) -> SkillResult:
    """
    执行一次 LLM Skill 调用。
    context = ContextBuilder 输出，包含格式化后的市场数据。
    失败时自动重试，超过重试次数返回 UNAVAILABLE。
    """
    if not is_available():
        return _fallback_result(spec, "API key not configured")

    tokens = spec.max_tokens

    for attempt in range(retries + 1):
        try:
            raw = chat_sync(
                system_prompt=spec.role_card,
                user_message=context,
                max_tokens=tokens,
            )
            data = _extract_json(raw)
            if data.pop('_partial', False):
                logger.warning(f"llm_skill_partial_json skill={spec.skill_id} attempt={attempt}: "
                               "response truncated, using recovered JSON")
            result = _build_skill_result(spec, data)
            logger.info(f"llm_skill_done skill={spec.skill_id} score={result.score} signal={result.signal.value}")
            return result

        except LengthExceededError as e:
            old_tokens = tokens
            tokens = min(tokens * 2, 4096)
            logger.warning(
                f"llm_skill_length_exceeded skill={spec.skill_id} attempt={attempt}: "
                f"max_tokens {old_tokens} → {tokens} ({e})"
            )
            if attempt == retries:
                return _fallback_result(spec, f"响应超长：{e}")

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"llm_skill_parse_error skill={spec.skill_id} attempt={attempt}: {e}")
            logger.debug(f"llm_skill_raw_response: {raw[:500]}")
            if attempt == retries:
                return _fallback_result(spec, f"输出解析失败：{e}")

        except Exception as e:
            logger.error(f"llm_skill_api_error skill={spec.skill_id} attempt={attempt}: {e}")
            if attempt == retries:
                return _fallback_result(spec, f"API调用失败：{e}")

    return _fallback_result(spec, "超过重试次数")


def _find_json_objects(text: str) -> list[tuple[int, int]]:
    """Bracket-counting: find all { ... } spans (string-aware, arbitrary nesting)."""
    spans = []
    i = 0
    while i < len(text):
        if text[i] == '{':
            depth = 1
            j = i + 1
            in_string = False
            escaped = False
            while j < len(text) and depth > 0:
                c = text[j]
                if escaped:
                    escaped = False
                    j += 1
                    continue
                if c == '\\' and in_string:
                    escaped = True
                    j += 1
                    continue
                if c == '"':
                    in_string = not in_string
                    j += 1
                    continue
                if not in_string:
                    if c == '{':
                        depth += 1
                    elif c == '}':
                        depth -= 1
                j += 1
            if depth == 0:
                spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


def _try_parse_json(candidate: str) -> dict:
    """Parse JSON with tolerance for common LLM mistakes."""
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    # Strip trailing comma before closing brace/bracket
    cleaned = re.sub(r',\s*([}\]])', r'\1', candidate)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Try removing single-line comments (// ...)
    cleaned2 = re.sub(r'//[^\n]*', '', candidate)
    try:
        return json.loads(cleaned2)
    except json.JSONDecodeError:
        pass
    raise


def _recover_partial_json(text: str, start: int) -> dict:
    """Attempt to recover a truncated JSON by closing open brackets/strings.
    Returns best-effort dict with an extra '_partial' key on success."""
    depth = 0
    in_string = False
    escaped = False
    last_good_pos = start  # position after last successfully closed value

    i = start
    while i < len(text):
        c = text[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if c == '\\' and in_string:
            escaped = True
            i += 1
            continue
        if c == '"':
            in_string = not in_string
            i += 1
            continue
        if not in_string:
            if c == '{' or c == '[':
                depth += 1
            elif c == '}' or c == ']':
                depth -= 1
                if depth == 0:
                    last_good_pos = i + 1
            elif c == ',':
                if depth == 1:  # top-level comma
                    last_good_pos = i
        i += 1

    if last_good_pos <= start:
        raise json.JSONDecodeError("truncated before any complete field", text[start:start+200], 0)

    fragment = text[start:last_good_pos].rstrip().rstrip(',').rstrip()
    # Close any open string
    if fragment.count('"') % 2 != 0:
        fragment += '"'
    # Close open brackets
    open_braces = fragment.count('{') - fragment.count('}')
    open_brackets = fragment.count('[') - fragment.count(']')
    fragment += '}' * open_braces + ']' * open_brackets

    result = _try_parse_json(fragment)
    if not isinstance(result, dict):
        raise json.JSONDecodeError("recovered JSON is not an object", fragment[:200], 0)
    result.setdefault('_partial', True)
    return result


def _extract_json(text: str) -> dict:
    """从 LLM 输出中提取 JSON，容忍前后缀文字和 markdown 代码块。"""
    if not text:
        raise json.JSONDecodeError("空响应", text, 0)

    # 策略1: 从 ```json ... ``` 代码块中提取
    m = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if m:
        block = m.group(1).strip()
        try:
            return _try_parse_json(block)
        except json.JSONDecodeError:
            pass

    # 策略2: bracket-counting 找到第一个完整 JSON 对象
    spans = _find_json_objects(text)
    for start, end in spans:
        try:
            return _try_parse_json(text[start:end])
        except json.JSONDecodeError:
            continue

    # 策略3: 尝试从不完整 JSON 中恢复（finish_reason=length 截断）
    first_brace = text.find('{')
    if first_brace != -1:
        try:
            logger.warning("attempting partial JSON recovery")
            return _recover_partial_json(text, first_brace)
        except json.JSONDecodeError:
            pass

    raise json.JSONDecodeError(f"未找到JSON，原始响应前200字: {text[:200]}", text, 0)


def _build_skill_result(spec: LLMSkillSpec, data: dict) -> SkillResult:
    score = max(1.0, min(9.0, float(data.get("score", 5.0))))
    raw_signal = data.get("signal", "中性")
    signal = {
        "看多": Signal.BULLISH,
        "中性": Signal.NEUTRAL,
        "看空": Signal.BEARISH,
    }.get(raw_signal, Signal.NEUTRAL)

    return SkillResult(
        skill_id=spec.skill_id,
        skill_name=spec.skill_name,
        agent_id=spec.agent_id,
        signal=signal,
        score=round(score, 1),
        data=data,
        summary=str(data.get("summary", ""))[:200],
        available=True,
    )


def _fallback_result(spec: LLMSkillSpec, error: str) -> SkillResult:
    return SkillResult(
        skill_id=spec.skill_id,
        skill_name=spec.skill_name,
        agent_id=spec.agent_id,
        signal=Signal.UNAVAILABLE,
        score=5.0,
        data={"error": error},
        summary=error,
        available=False,
    )
