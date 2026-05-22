from __future__ import annotations
"""
Skill 21: 研报检索 — 语义搜索已索引研报，聚合机构观点，Claude生成综合摘要。

依赖: chromadb（与 index_report.py 共用同一 collection）

评分逻辑:
    按检索到的机构 overall_view 加权平均
    看多=8.0 / 中性=5.0 / 看空=2.0 → 机构共识评分

流程:
    1. 向量检索 top_k 相关 chunks
    2. 按机构去重聚合观点
    3. 调用 Claude 综合生成针对用户问题的摘要
    4. 根据机构共识计算 score 和 signal
"""

import anthropic
from config import ANTHROPIC_API_KEY, CLAUDE_MODEL
from data_types import SkillResult, Signal

# 复用 index_report 中的 chromadb 初始化逻辑
from skills.report.index_report import _get_chroma_collection

VIEW_SCORES = {"看多": 8.0, "中性": 5.0, "看空": 2.0}

SYNTHESIS_SYSTEM = """
你是黄金市场研报分析师。根据检索到的研报片段，简洁回答用户问题。

要求：
- 明确指出哪家机构持什么立场（看多/中性/看空）
- 聚焦于用户问题，不要跑题
- 控制在150字以内
- 末尾用一句话总结：多家机构共识偏多/偏空/存在分歧
- 不要输出免责声明（由外层系统统一添加）
"""


def _synthesize(query: str, docs: list[str], metas: list[dict]) -> str:
    """调用 Claude 综合检索内容，生成针对用户问题的摘要"""
    # 构造上下文：每段附带来源、日期、立场
    parts = []
    for doc, meta in zip(docs, metas):
        source = meta.get("source", "未知机构")
        date   = meta.get("date",   "")
        view   = meta.get("overall_view", "中性")
        parts.append(f"[{source} {date} 立场:{view}]\n{doc[:300]}")

    context = "\n\n---\n\n".join(parts)

    try:
        client   = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=400,
            system=SYNTHESIS_SYSTEM,
            messages=[{
                "role":    "user",
                "content": f"用户问题：{query}\n\n检索到的研报内容：\n{context}",
            }],
        )
        return response.content[0].text.strip()
    except Exception as e:
        return f"综合摘要生成失败：{e}"


def search_reports(query: str, adapter=None, top_k: int = 5) -> SkillResult:
    # ── 初始化向量库 ─────────────────────────────────────────────
    collection, err = _get_chroma_collection()
    if collection is None:
        return SkillResult(
            skill_id="report_search", skill_name="研报检索",
            agent_id="report", signal=Signal.UNAVAILABLE, score=5.0,
            data={"sources_cited": [], "retrieved_count": 0, "institution_views": {}},
            summary=f"向量库不可用：{err}", available=False,
        )

    total_docs = collection.count()
    if total_docs == 0:
        return SkillResult(
            skill_id="report_search", skill_name="研报检索",
            agent_id="report", signal=Signal.NEUTRAL, score=5.0,
            data={"sources_cited": [], "retrieved_count": 0, "institution_views": {}},
            summary="研报库为空，请先通过 /api/reports/upload 上传研报",
            available=True,
        )

    # ── 向量检索 ─────────────────────────────────────────────────
    try:
        results = collection.query(
            query_texts=[query],
            n_results=min(top_k, total_docs),
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        return SkillResult(
            skill_id="report_search", skill_name="研报检索",
            agent_id="report", signal=Signal.UNAVAILABLE, score=5.0,
            data={"sources_cited": [], "retrieved_count": 0, "institution_views": {}},
            summary=f"检索失败：{e}", available=False,
        )

    docs      = results["documents"][0]
    metas     = results["metadatas"][0]
    distances = results["distances"][0]

    if not docs:
        return SkillResult(
            skill_id="report_search", skill_name="研报检索",
            agent_id="report", signal=Signal.NEUTRAL, score=5.0,
            data={"sources_cited": [], "retrieved_count": 0, "institution_views": {}},
            summary=f'未找到与"{query}"相关的研报内容',
            available=True,
        )

    # ── 按机构聚合观点（同机构只保留相关度最高的条目）──────────
    institution_views: dict[str, dict] = {}
    for doc, meta, dist in zip(docs, metas, distances):
        source = meta.get("source", "未知机构")
        if source in institution_views:
            continue   # 已有该机构条目，跳过（distances已升序，第一条最相关）
        pt_raw = meta.get("price_target_12m", -1.0)
        institution_views[source] = {
            "overall_view":     meta.get("overall_view", "中性"),
            "date":             meta.get("date", ""),
            "price_target_12m": float(pt_raw) if pt_raw and pt_raw > 0 else None,
            "report_summary":   meta.get("summary", ""),
            "relevance":        round(1 - float(dist), 3),   # 余弦距离转相似度
        }

    sources_cited = list(institution_views.keys())

    # ── 机构共识评分 ──────────────────────────────────────────────
    view_score_list = [
        VIEW_SCORES.get(v["overall_view"], 5.0)
        for v in institution_views.values()
    ]
    consensus_score = round(
        sum(view_score_list) / len(view_score_list), 1
    ) if view_score_list else 5.0

    bull_count  = sum(1 for v in institution_views.values() if v["overall_view"] == "看多")
    bear_count  = sum(1 for v in institution_views.values() if v["overall_view"] == "看空")
    total_insts = len(institution_views)

    if consensus_score >= 6.5:
        signal      = Signal.BULLISH
        consensus_desc = f"{bull_count}/{total_insts}家机构看多，共识偏多"
    elif consensus_score <= 3.5:
        signal      = Signal.BEARISH
        consensus_desc = f"{bear_count}/{total_insts}家机构看空，共识偏空"
    else:
        signal      = Signal.NEUTRAL
        consensus_desc = "机构观点存在分歧，无明确共识"

    # ── Claude 综合摘要 ───────────────────────────────────────────
    synthesis = _synthesize(query, docs, metas)

    return SkillResult(
        skill_id="report_search",
        skill_name="研报检索",
        agent_id="report",
        signal=signal,
        score=consensus_score,
        data={
            "sources_cited":     sources_cited,
            "retrieved_count":   len(docs),
            "institution_views": institution_views,
            "consensus_desc":    consensus_desc,
            "synthesis":         synthesis,
        },
        summary=synthesis[:300] if synthesis else consensus_desc,
        available=True,
    )