"""
Skill 18: PDF解析 — 提取研报文本、清洗、分块。

依赖: PyMuPDF (pip install pymupdf)
输出字段:
    report_id   : 文件名（无后缀）
    file_hash   : SHA256前16位，用于去重
    source      : 机构名（从元数据提取，失败则"未知机构"）
    title       : 报告标题（从元数据提取，失败则用文件名）
    date        : 创建日期（从元数据提取，失败则用文件修改时间）
    page_count  : 页数
    chunks      : 分块列表，每块附带起始页码
    raw_text    : 清洗后全文
"""

import hashlib
import os
import re
from datetime import datetime


def _clean_text(text: str) -> str:
    """清洗PDF提取的原始文本"""
    # 合并多余空行（3行以上缩为2行）
    text = re.sub(r'\n{3,}', '\n\n', text)
    # 合并行内多余空格
    text = re.sub(r'[ \t]{2,}', ' ', text)
    # 删除只含页码的行（纯数字行）
    text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)
    return text.strip()


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    优先在句子边界分块（。？！\\n），避免截断语义。
    单句超过chunk_size时退化为字符硬切。
    """
    # 按中文句末标点或段落换行切句
    sentences = re.split(r'(?<=[。？！\n])', text)
    chunks, current = [], ""

    for sent in sentences:
        if len(current) + len(sent) <= chunk_size:
            current += sent
        else:
            if current.strip():
                chunks.append(current.strip())
            # 单句过长：字符硬切（带overlap）
            if len(sent) > chunk_size:
                for i in range(0, len(sent), chunk_size - overlap):
                    part = sent[i: i + chunk_size]
                    if part.strip():
                        chunks.append(part.strip())
                current = ""
            else:
                current = sent

    if current.strip():
        chunks.append(current.strip())

    return [c for c in chunks if c]


def _parse_pdf_date(raw_date: str) -> str:
    """
    PyMuPDF返回的日期格式：D:20250501120000+00'00'
    尝试解析为 YYYY-MM-DD，失败返回空字符串
    """
    if not raw_date:
        return ""
    try:
        # 去掉 D: 前缀，取前8位数字
        digits = re.sub(r'\D', '', raw_date)[:8]
        if len(digits) == 8:
            return f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}"
    except Exception:
        pass
    return ""


def parse_pdf(file_path: str) -> dict:
    report_id = os.path.splitext(os.path.basename(file_path))[0]

    # 文件存在性检查
    if not os.path.exists(file_path):
        return {
            "report_id":  report_id,
            "file_hash":  "",
            "source":     "未知机构",
            "title":      report_id,
            "date":       "",
            "page_count": 0,
            "chunks":     [],
            "raw_text":   "",
            "error":      f"文件不存在：{file_path}",
        }

    # SHA256 哈希（前16位，用于去重）
    with open(file_path, "rb") as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()[:16]

    try:
        import fitz  # PyMuPDF

        doc      = fitz.open(file_path)
        meta     = doc.metadata or {}

        # 从元数据提取基础信息
        source = (meta.get("author") or "").strip() or "未知机构"
        title  = (meta.get("title")  or "").strip() or report_id
        date   = _parse_pdf_date(meta.get("creationDate", ""))

        # 若元数据无日期，用文件修改时间
        if not date:
            mtime = os.path.getmtime(file_path)
            date  = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d")

        # 逐页提取文本，记录页码
        page_texts = []
        for page_num, page in enumerate(doc, start=1):
            page_text = page.get_text()
            if page_text.strip():
                page_texts.append((page_num, page_text))
        doc.close()

        raw_text   = _clean_text("\n".join(t for _, t in page_texts))
        chunks     = _chunk_text(raw_text)
        page_count = len(page_texts)

    except ImportError:
        return {
            "report_id":  report_id,
            "file_hash":  file_hash,
            "source":     "未知机构",
            "title":      report_id,
            "date":       "",
            "page_count": 0,
            "chunks":     ["（PyMuPDF未安装，请 pip install pymupdf）"],
            "raw_text":   "",
            "error":      "PyMuPDF未安装",
        }
    except Exception as e:
        return {
            "report_id":  report_id,
            "file_hash":  file_hash,
            "source":     "未知机构",
            "title":      report_id,
            "date":       "",
            "page_count": 0,
            "chunks":     [],
            "raw_text":   "",
            "error":      f"PDF解析失败：{e}",
        }

    return {
        "report_id":  report_id,
        "file_hash":  file_hash,
        "source":     source,
        "title":      title,
        "date":       date,
        "page_count": page_count,
        "chunks":     chunks,
        "raw_text":   raw_text,
    }