"""
统一 LLM 客户端 — 同时支持 DeepSeek (OpenAI 协议) 和 Anthropic Claude。

根据 LLM_PROVIDER 配置自动选择后端，对上层暴露统一接口:
- chat_sync(system, user, max_tokens) → str
- chat_async(system, user, max_tokens) → str
- chat_stream_async(system, user, max_tokens) → AsyncIterator[str]
"""

import logging
from httpx import Timeout
from config import (
    LLM_PROVIDER, ANTHROPIC_API_KEY, CLAUDE_MODEL,
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL,
)

logger = logging.getLogger("gold_analyzer.llm_client")


class LengthExceededError(RuntimeError):
    """Raised when the LLM response is truncated due to token limit."""
    pass


def _is_deepseek() -> bool:
    return LLM_PROVIDER == "deepseek"


def _is_openai() -> bool:
    return LLM_PROVIDER in ("openai", "gpt")


def _api_key() -> str:
    if _is_deepseek():
        return DEEPSEEK_API_KEY
    if _is_openai():
        return OPENAI_API_KEY
    return ANTHROPIC_API_KEY


def _model() -> str:
    if _is_deepseek():
        return DEEPSEEK_MODEL
    if _is_openai():
        return OPENAI_MODEL
    return CLAUDE_MODEL


def is_available() -> bool:
    """LLM API 是否可用（已配置 key）。"""
    key = _api_key()
    return bool(key) and key not in {
        "your_key_here",
        "your_deepseek_key_here",
        "your_openai_key_here",
    }


def _openai_client_kwargs() -> dict:
    kwargs = {"api_key": OPENAI_API_KEY, "timeout": Timeout(60.0, connect=10.0)}
    if OPENAI_BASE_URL:
        kwargs["base_url"] = OPENAI_BASE_URL
    return kwargs


def _openai_chat_kwargs(max_tokens: int, stream: bool = False) -> dict:
    kwargs = {
        "model": OPENAI_MODEL,
        "temperature": 0.3,
        "messages": [],
    }
    if OPENAI_MODEL.startswith(("gpt-5", "o1", "o3", "o4")):
        kwargs["max_completion_tokens"] = max_tokens
    else:
        kwargs["max_tokens"] = max_tokens
    if stream:
        kwargs["stream"] = True
    return kwargs


# ═══════════════════════════════════════════════════════════════════════════
# 同步调用（llm_skill_harness 用）
# ═══════════════════════════════════════════════════════════════════════════

def chat_sync(system_prompt: str, user_message: str, max_tokens: int = 800) -> str:
    """同步聊天，返回完整文本响应。"""
    if _is_deepseek():
        return _deepseek_chat_sync(system_prompt, user_message, max_tokens)
    elif _is_openai():
        return _openai_chat_sync(system_prompt, user_message, max_tokens)
    else:
        return _claude_chat_sync(system_prompt, user_message, max_tokens)


def _openai_chat_sync(system_prompt: str, user_message: str, max_tokens: int) -> str:
    from openai import OpenAI

    client = OpenAI(**_openai_client_kwargs())
    kwargs = _openai_chat_kwargs(max_tokens)
    kwargs["messages"] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]
    resp = client.chat.completions.create(**kwargs)
    choice = resp.choices[0]
    content = choice.message.content
    finish = choice.finish_reason

    if finish == "length":
        if not content:
            raise LengthExceededError(f"OpenAI empty content (finish_reason=length, max_tokens={max_tokens})")
        logger.warning(f"OpenAI truncated (finish_reason=length, max_tokens={max_tokens})")

    if not content:
        raise RuntimeError(f"OpenAI returned empty content (finish_reason={finish})")
    return content


def _deepseek_chat_sync(system_prompt: str, user_message: str, max_tokens: int) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL, timeout=Timeout(60.0, connect=10.0))
    resp = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        max_tokens=max_tokens,
        temperature=0.3,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    choice = resp.choices[0]
    content = choice.message.content
    finish = choice.finish_reason

    if finish == "length":
        if not content:
            raise LengthExceededError(f"DeepSeek empty content (finish_reason=length, max_tokens={max_tokens})")
        logger.warning(f"DeepSeek truncated (finish_reason=length, max_tokens={max_tokens})")

    if not content:
        raise RuntimeError(f"DeepSeek returned empty content (finish_reason={finish})")
    return content


def _claude_chat_sync(system_prompt: str, user_message: str, max_tokens: int) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    )
    return resp.content[0].text


# ═══════════════════════════════════════════════════════════════════════════
# 异步单次调用（router_agent 用）
# ═══════════════════════════════════════════════════════════════════════════

async def chat_async(system_prompt: str, user_message: str, max_tokens: int = 256) -> str:
    """异步聊天，返回完整文本响应。"""
    if _is_deepseek():
        return await _deepseek_chat_async(system_prompt, user_message, max_tokens)
    elif _is_openai():
        return await _openai_chat_async(system_prompt, user_message, max_tokens)
    else:
        return await _claude_chat_async(system_prompt, user_message, max_tokens)


async def _openai_chat_async(system_prompt: str, user_message: str, max_tokens: int) -> str:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(**_openai_client_kwargs())
    kwargs = _openai_chat_kwargs(max_tokens)
    kwargs["messages"] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]
    resp = await client.chat.completions.create(**kwargs)
    content = resp.choices[0].message.content
    if not content:
        finish = resp.choices[0].finish_reason
        raise RuntimeError(f"OpenAI async empty content (finish_reason={finish})")
    return content


async def _deepseek_chat_async(system_prompt: str, user_message: str, max_tokens: int) -> str:
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL, timeout=Timeout(60.0, connect=10.0))
    resp = await client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        max_tokens=max_tokens,
        temperature=0.3,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    content = resp.choices[0].message.content
    if not content:
        finish = resp.choices[0].finish_reason
        raise RuntimeError(f"DeepSeek async empty content (finish_reason={finish})")
    return content


async def _claude_chat_async(system_prompt: str, user_message: str, max_tokens: int) -> str:
    import anthropic

    client = anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
    resp = await client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    )
    return resp.content[0].text


# ═══════════════════════════════════════════════════════════════════════════
# 异步流式调用（synthesis_agent 用）
# ═══════════════════════════════════════════════════════════════════════════

async def chat_stream_async(system_prompt: str, user_message: str, max_tokens: int = 2048):
    """异步流式聊天，yield 每个 text chunk。"""
    if _is_deepseek():
        async for chunk in _deepseek_chat_stream(system_prompt, user_message, max_tokens):
            yield chunk
    elif _is_openai():
        async for chunk in _openai_chat_stream(system_prompt, user_message, max_tokens):
            yield chunk
    else:
        async for chunk in _claude_chat_stream(system_prompt, user_message, max_tokens):
            yield chunk


async def _openai_chat_stream(system_prompt: str, user_message: str, max_tokens: int):
    from openai import AsyncOpenAI

    client = AsyncOpenAI(**_openai_client_kwargs())
    kwargs = _openai_chat_kwargs(max_tokens, stream=True)
    kwargs["messages"] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]
    stream = await client.chat.completions.create(**kwargs)
    async for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            yield delta.content


async def _deepseek_chat_stream(system_prompt: str, user_message: str, max_tokens: int):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL, timeout=Timeout(60.0, connect=10.0))
    stream = await client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        max_tokens=max_tokens,
        temperature=0.3,
        stream=True,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            yield delta.content


async def _claude_chat_stream(system_prompt: str, user_message: str, max_tokens: int):
    import anthropic

    client = anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
    async with client.messages.stream(
        model=CLAUDE_MODEL,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        async for event in stream:
            if event.type == "content_block_delta" and event.delta.type == "text_delta":
                yield event.delta.text
