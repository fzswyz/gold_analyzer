"""积存金智能分析助手 — FastAPI 应用（orchestrator 驱动）。"""

import asyncio
import json
import logging
import os
import time
from collections import defaultdict
from datetime import datetime
from typing import AsyncGenerator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from config import REPORTS_DIR
from orchestrator import Orchestrator
from security import detect_injection, sanitize_input

logger = logging.getLogger("gold_analyzer.main")

app = FastAPI(title="积存金智能分析助手")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(REPORTS_DIR, exist_ok=True)
orchestrator = Orchestrator()

# ── Rate limiting (in-memory) ─────────────────────────────────────────
_rate_limit_store: dict[str, list[float]] = defaultdict(list)
RATE_LIMITS = {"chat": (5, 60), "dashboard": (10, 60)}  # (max_req, window_sec)


def _check_rate_limit(client_ip: str, endpoint: str = "default") -> bool:
    """True if request is allowed, False if rate limited."""
    key = f"{client_ip}:{endpoint}"
    now = time.time()
    max_req, window = RATE_LIMITS.get(endpoint, (10, 60))
    _rate_limit_store[key] = [t for t in _rate_limit_store[key] if now - t < window]
    if len(_rate_limit_store[key]) >= max_req:
        return False
    _rate_limit_store[key].append(now)
    return True


# ── Lifecycle ─────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    """预加载缓存，加速首次请求。"""
    try:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, orchestrator.adapter.get_gold_daily, 5)
        logger.info("startup cache warm complete")
    except Exception:
        logger.warning("startup cache warm failed", exc_info=True)


@app.get("/")
async def index():
    return FileResponse("static/index.html")


# ── Chat (SSE) ────────────────────────────────────────────────────────

MAX_MESSAGE_LENGTH = 2000


@app.post("/api/chat")
async def chat(request: Request):
    """
    主对话接口 — SSE 流式输出。
    Request: {"message": str, "history": list}
    """
    # Rate limit
    client_ip = request.client.host if request.client else "unknown"
    if not _check_rate_limit(client_ip, "chat"):
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")

    # Content-Type check
    ct = request.headers.get("content-type", "").split(";")[0].strip()
    if ct != "application/json":
        raise HTTPException(status_code=415, detail="Content-Type must be application/json")

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    user_message = sanitize_input(body.get("message", ""))

    # Validation
    if not user_message:
        raise HTTPException(status_code=400, detail="消息不能为空")
    if len(user_message) > MAX_MESSAGE_LENGTH:
        raise HTTPException(status_code=400, detail=f"消息过长，最多{MAX_MESSAGE_LENGTH}字符")
    if detect_injection(user_message):
        logger.warning(f"Injection attempt from {client_ip}: {user_message[:100]}")
        raise HTTPException(status_code=400, detail="输入包含无效内容")

    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            async for event_name, data in orchestrator.run_stream(user_message):
                yield f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
        except Exception:
            logger.error("chat stream error", exc_info=True)
            yield f"event: error\ndata: {json.dumps({'error': '分析服务异常，请稍后重试'}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ── Dashboard ─────────────────────────────────────────────────────────

DASHBOARD_TIMEOUT = 30.0


@app.get("/api/dashboard")
async def dashboard(request: Request):
    """仪表盘初始数据 — 并发调用所有 Agent，30s 超时。"""
    client_ip = request.client.host if request.client else "unknown"
    if not _check_rate_limit(client_ip, "dashboard"):
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")

    try:
        agent_results = await asyncio.wait_for(
            orchestrator.run_all_agents(), timeout=DASHBOARD_TIMEOUT
        )
    except asyncio.TimeoutError:
        logger.warning("Dashboard agent run timed out, returning partial results")
        from data_types import AgentResult, Signal
        agent_results = [
            AgentResult(agent_id=aid, agent_name=aid, agent_signal=Signal.NEUTRAL,
                        agent_score=5.0, agent_summary="加载超时")
            for aid in ["technical", "macro", "flow", "season"]
        ]

    synthesis = orchestrator.synthesis.build_synthesis_result("", agent_results)

    # 当前金价
    adapter = orchestrator.adapter
    df = adapter.get_gold_daily(years=1)
    current = float(df["close"].iloc[-1])
    prev = float(df["close"].iloc[-2])
    change_pct = round((current / prev - 1) * 100, 2)

    # 研报数量
    report_count = 0
    if os.path.exists(REPORTS_DIR):
        report_count = len([f for f in os.listdir(REPORTS_DIR) if f.endswith(".pdf")])

    from orchestrator import _serialize

    return {
        "current_price": current,
        "price_change_pct": change_pct,
        "overall_score": synthesis.overall_score,
        "overall_signal": synthesis.overall_signal.value,
        "dimension_scores": synthesis.dimension_scores,
        "dca_multiplier": synthesis.dca_multiplier,
        "agent_results": _serialize(agent_results),
        "report_count": report_count,
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


# ── Chart data ────────────────────────────────────────────────────────

@app.get("/api/chart-data")
async def chart_data():
    """返回前端图表所需历史数据。"""
    adapter = orchestrator.adapter
    df = adapter.get_gold_daily(years=5)
    recent = df.iloc[-126:]

    closes = df["close"]
    ma20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
    ma60 = float(closes.ewm(span=60, adjust=False).mean().iloc[-1])

    real_rates = adapter.get_macro_series("real_rate_10y", years=3)
    rates_data = [{"date": str(d.date()), "value": round(float(v), 2)}
                  for d, v in zip(real_rates.index[-252:], real_rates.values[-252:])]

    cot = adapter.get_cot_data(weeks=52)
    cot_data = [{"date": str(r["date"])[:10], "net_long": int(r["net_long"])}
                for _, r in cot.iterrows()]

    mr = df.copy()
    mr["date"] = __import__("pandas").to_datetime(mr["date"])
    mr["month"] = mr["date"].dt.month
    mr["year"] = mr["date"].dt.year
    win_rates = []
    for m in range(1, 13):
        m_returns = []
        for (y, mn), g in mr.groupby(["year", "month"]):
            if mn == m and len(g) >= 3:
                ret = (float(g["close"].iloc[-1]) / float(g["close"].iloc[0]) - 1) * 100
                m_returns.append(ret)
        wr = round(sum(1 for r in m_returns if r > 0) / len(m_returns), 2) if m_returns else 0.5
        win_rates.append(wr)

    return {
        "price_history": recent[["date", "open", "high", "low", "close", "volume"]].to_dict(orient="records"),
        "ma20": ma20,
        "ma60": ma60,
        "real_rates": rates_data,
        "cot_history": cot_data,
        "monthly_win_rates": win_rates,
    }


# ── Report management ─────────────────────────────────────────────────

@app.post("/api/reports/upload")
async def upload_report(file: UploadFile = File(...), source: str = "", date: str = ""):
    """上传研报 PDF，触发 ingest 流程。"""
    if not file.filename.endswith(".pdf"):
        return {"error": "仅支持 PDF 文件"}
    if file.size and file.size > 50 * 1024 * 1024:
        return {"error": "文件过大，限制50MB"}

    os.makedirs(REPORTS_DIR, exist_ok=True)
    file_path = os.path.join(REPORTS_DIR, file.filename)
    with open(file_path, "wb") as f:
        f.write(await file.read())

    insights = await orchestrator.ingest_report(file_path, source, date)
    return {"status": "ok", **insights}


@app.get("/api/reports")
async def list_reports():
    """列出已索引的研报。"""
    reports = []
    if os.path.exists(REPORTS_DIR):
        for fname in os.listdir(REPORTS_DIR):
            if fname.endswith(".pdf"):
                fpath = os.path.join(REPORTS_DIR, fname)
                reports.append({
                    "report_id": os.path.splitext(fname)[0],
                    "filename": fname,
                    "upload_time": datetime.fromtimestamp(os.path.getmtime(fpath)).strftime("%Y-%m-%d %H:%M"),
                })
    return {"reports": reports}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
