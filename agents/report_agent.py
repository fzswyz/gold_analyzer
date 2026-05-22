"""Agent 6: 研报解析 — 结构化研报入库管线，支持查询/上传双模式。

职责：
1. 查询模式：向量检索 + 观点聚合
2. 上传模式：PDF解析 → 观点提取 → 向量索引，含文件校验
3. 多机构观点汇总与分歧检测
"""

import os
import hashlib

from data_adapter import DataAdapter
from agents.base_agent import BaseAgent
from data_types import AgentResult, SkillResult, Signal
from skills.report import parse_pdf, extract_insights, index_report, search_reports
from config import REPORTS_DIR


class ReportAgent(BaseAgent):
    AGENT_ID = "report"
    AGENT_NAME = "研报解析Agent"

    # 支持的机构名称映射（用于来源标准化）
    INSTITUTION_ALIASES = {
        "gs": "Goldman Sachs", "goldman": "Goldman Sachs",
        "ms": "Morgan Stanley", "morgan": "Morgan Stanley",
        "jpm": "J.P. Morgan", "jpmorgan": "J.P. Morgan",
        "citi": "Citi", "citic": "中信证券",
        "ubs": "UBS", "hsbc": "HSBC",
    }

    async def run(self, query: str = "") -> AgentResult:
        """查询模式：向量检索已索引研报，聚合机构观点。"""
        loop = __import__("asyncio").get_event_loop()
        result = await loop.run_in_executor(None, search_reports, query, self.adapter)

        # 聚合现有研报观点
        opinion_summary, report_count = self._aggregate_opinions()

        return AgentResult(
            agent_id=self.AGENT_ID,
            agent_name=self.AGENT_NAME,
            skill_results=[result],
            agent_signal=result.signal,
            agent_score=result.score,
            agent_summary=opinion_summary or result.summary,
            data={"report_count": report_count},
        )

    async def ingest(self, file_path: str, source: str = "", date: str = "") -> dict:
        """上传模式：PDF解析 → 观点提取 → 向量索引。

        处理管线：
        1. 文件校验（格式、大小）
        2. PDF文本提取 + 分块
        3. 观点/价格目标提取
        4. 向量索引写入
        """
        loop = __import__("asyncio").get_event_loop()

        # 1. 文件校验
        validation = self._validate_file(file_path)
        if not validation["valid"]:
            return {"status": "error", "message": validation["message"]}

        # 2. PDF解析
        parsed = await loop.run_in_executor(None, parse_pdf, file_path)

        # 3. 观点提取
        insights = extract_insights(parsed["report_id"], parsed.get("raw_text", ""))
        insights["source"] = source or insights.get("source", "未知机构")
        insights["date"] = date or insights.get("date", "")

        # 4. 来源标准化
        insights["source"] = self._normalize_source(insights["source"])

        # 5. 向量索引
        await loop.run_in_executor(None, index_report, {**parsed, **insights})

        # 6. 计算文件指纹（去重用）
        file_hash = self._compute_hash(file_path)

        return {
            "status": "ok",
            "file_hash": file_hash,
            **parsed,
            **insights,
        }

    def _validate_file(self, file_path: str) -> dict:
        """文件校验。"""
        if not os.path.exists(file_path):
            return {"valid": False, "message": "文件不存在"}
        if not file_path.lower().endswith(".pdf"):
            return {"valid": False, "message": "仅支持PDF文件"}
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        if size_mb > 50:
            return {"valid": False, "message": f"文件过大（{size_mb:.1f}MB > 50MB限制）"}
        return {"valid": True, "message": ""}

    def _normalize_source(self, source: str) -> str:
        """机构名称标准化。"""
        lower = source.lower().strip()
        for alias, canonical in self.INSTITUTION_ALIASES.items():
            if alias in lower:
                return canonical
        return source

    def _compute_hash(self, file_path: str) -> str:
        """计算文件SHA256指纹。"""
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()[:16]

    def _aggregate_opinions(self) -> tuple[str, int]:
        """聚合已入库研报的机构观点。返回(摘要, 数量)。"""
        if not os.path.exists(REPORTS_DIR):
            return "", 0

        pdf_files = [f for f in os.listdir(REPORTS_DIR) if f.endswith(".pdf")]
        if not pdf_files:
            return "暂无已入库研报，可上传机构研报获取专业观点参考", 0

        return f"已入库{len(pdf_files)}份研报，可输入具体问题进行检索", len(pdf_files)
