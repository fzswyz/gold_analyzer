"""
Skill 20: 向量索引 — 将研报chunks写入 chromadb 向量数据库。

依赖:
    pip install chromadb sentence-transformers

Embedding 策略:
    优先使用 sentence-transformers paraphrase-multilingual-MiniLM-L12-v2
    （支持中英文，本地运行，无需API）
    失败时降级为 chromadb DefaultEmbeddingFunction

去重逻辑:
    基于 file_hash（SHA256前16位）检查是否已索引
    相同 hash → 跳过；不同 hash 但同一 report_id → 先删旧再写新

report_data 预期字段（来自 parse_pdf + extract_insights 合并）:
    必须: report_id, chunks, file_hash
    可选: source, title, date, overall_view, price_target_12m, summary
"""

import os
from config import CHROMA_DIR


def _get_chroma_collection():
    """初始化 chromadb 客户端和 collection，返回 (collection, error_msg)"""
    try:
        import chromadb
    except ImportError:
        return None, "chromadb 未安装，请 pip install chromadb"

    try:
        from chromadb.utils import embedding_functions
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="paraphrase-multilingual-MiniLM-L12-v2"
        )
    except Exception:
        # 降级到 chromadb 内置 embedding
        try:
            from chromadb.utils import embedding_functions
            ef = embedding_functions.DefaultEmbeddingFunction()
        except Exception as e:
            return None, f"Embedding 函数初始化失败：{e}"

    try:
        os.makedirs(CHROMA_DIR, exist_ok=True)
        client     = chromadb.PersistentClient(path=CHROMA_DIR)
        collection = client.get_or_create_collection(
            name="gold_reports",
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},   # 余弦相似度
        )
        return collection, None
    except Exception as e:
        return None, f"chromadb 初始化失败：{e}"


def index_report(report_data: dict) -> dict:
    """
    将研报写入向量库。

    返回值:
        {"status": "indexed",          "report_id": ..., "chunk_count": N}
        {"status": "already_indexed",  "report_id": ..., "chunk_count": N}
        {"status": "updated",          "report_id": ..., "chunk_count": N}
        {"status": "error",            "report_id": ..., "error": "..."}
    """
    report_id = report_data.get("report_id", "unknown")
    chunks    = report_data.get("chunks", [])
    file_hash = report_data.get("file_hash", "")

    # chunks 为空则跳过
    if not chunks:
        return {
            "status":    "error",
            "report_id": report_id,
            "error":     "chunks 为空，无内容可索引",
        }

    collection, err = _get_chroma_collection()
    if collection is None:
        return {"status": "error", "report_id": report_id, "error": err}

    # ── 去重检查 ─────────────────────────────────────────────────
    if file_hash:
        existing_by_hash = collection.get(
            where={"file_hash": file_hash},
            limit=1,
        )
        if existing_by_hash["ids"]:
            return {
                "status":      "already_indexed",
                "report_id":   report_id,
                "chunk_count": len(existing_by_hash["ids"]),
            }

    # 同一 report_id 有旧版本时先删除（允许同报告重新索引）
    existing_by_id = collection.get(
        where={"report_id": report_id},
        limit=1,
    )
    is_update = bool(existing_by_id["ids"])
    if is_update:
        old_ids = collection.get(where={"report_id": report_id})["ids"]
        if old_ids:
            collection.delete(ids=old_ids)

    # ── 构造 metadata（每个chunk独立存一份）─────────────────────
    source       = str(report_data.get("source", "未知机构"))
    title        = str(report_data.get("title",  report_id))
    date         = str(report_data.get("date",   ""))
    overall_view = str(report_data.get("overall_view", "中性"))
    price_12m    = report_data.get("price_target_12m")
    summary      = str(report_data.get("summary", ""))[:200]

    chunk_ids  = [f"{report_id}_chunk_{i}" for i in range(len(chunks))]
    metadatas  = [
        {
            "report_id":        report_id,
            "file_hash":        file_hash,
            "source":           source,
            "title":            title,
            "date":             date,
            "overall_view":     overall_view,
            "price_target_12m": float(price_12m) if price_12m else -1.0,
            "summary":          summary,
            "chunk_index":      i,
        }
        for i in range(len(chunks))
    ]

    # ── 写入向量库 ───────────────────────────────────────────────
    try:
        # chromadb 单次 add 有 batch 限制，分批写入（每批100条）
        BATCH_SIZE = 100
        for batch_start in range(0, len(chunks), BATCH_SIZE):
            collection.add(
                ids=       chunk_ids[batch_start: batch_start + BATCH_SIZE],
                documents= chunks[batch_start:    batch_start + BATCH_SIZE],
                metadatas= metadatas[batch_start: batch_start + BATCH_SIZE],
            )
    except Exception as e:
        return {"status": "error", "report_id": report_id, "error": f"写入失败：{e}"}

    return {
        "status":      "updated" if is_update else "indexed",
        "report_id":   report_id,
        "chunk_count": len(chunks),
        "source":      source,
        "date":        date,
    }