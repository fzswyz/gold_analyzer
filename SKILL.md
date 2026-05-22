---
name: gold_analyzer
description: Use this skill for gold market analysis, accumulated gold investment analysis, technical/macro/flow/seasonality signals, gold dashboard checks, and gold research report ingestion or summarization.
metadata:
  short-description: Gold market multi-agent analyzer
---

# Gold Analyzer

Use this skill when the user asks for gold market analysis, accumulated gold investment analysis, gold price technical signals, macro/real-rate/dollar signals, ETF/COT/SGE flow signals, seasonality checks, or research-report ingestion for gold.

## What Is Included

- FastAPI app in `main.py` with endpoints for chat, dashboard data, chart data, and PDF report upload.
- Multi-agent orchestration in `orchestrator.py`.
- Agents under `agents/`: technical, macro, flow, seasonality, report, routing, and synthesis.
- Signal tools under `skills/`: price, macro, flow, season, and report helpers.
- Frontend entrypoint at `static/index.html`.

## Runtime

Install Python dependencies from `requirements.txt` before running the app if they are not already installed.

Run from this skill directory:

```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Common environment variables:

- `DATA_SOURCE`: `mock`, `free`, `tqsdk`, or `wind`; defaults to `mock`.
- `LLM_PROVIDER`: `anthropic`, `deepseek`, `openai`, or `gpt`; defaults to `anthropic`.
- `ANTHROPIC_API_KEY`, `CLAUDE_MODEL`
- `DEEPSEEK_API_KEY`, `DEEPSEEK_BASE_URL`, `DEEPSEEK_MODEL`
- `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`
- `FRED_API_KEY`, `TQ_USERNAME`, `TQ_PASSWORD`

## Notes For Codex

- Prefer the app/orchestrator entrypoints over reimplementing analysis logic.
- For a local preview, start `uvicorn` from the skill directory and open `http://127.0.0.1:8000/`.
- If dependencies or market data access are unavailable, the project is designed to fall back to mock or rule-based behavior in several paths.
- Do not treat generated signals as investment advice; frame outputs as analytical market signals and risk considerations.

## Forecast Report Harness

When the user asks for a next-day, next-session, Monday, weekly, AU/SHFE, COMEX, spot gold, or gold-price走势预测, output the report in this structure:

1. Title: `{date_or_session}黄金走势预测` or `{contract}金价走势预测`.
2. `一、近期走势回顾`: include an OHLCV table when rows are available. Columns: 日期、星期、收盘、涨跌、最高、最低、振幅、成交量. After the table, summarize volume, premium/discount, candlestick compression, and cross-market confirmation.
3. `二、技术指标矩阵`: include indicator table with 价格、RSI(14)、MACD柱、Stoch K/D、布林位置、20日均量, plus supplemental ATR/MA5/MA10/MA20/MA60/周跌幅 when available.
4. `三、关键结构变化`: use numbered subsections. Cover MA5/MA10/MA20争夺、K线形态与缩量、MACD动量、Stoch交叉、周线/短周期结构.
5. `四、宏观/资金面`: table for DXY、VIX、GDX、GLD、COMEX GC、USD/CNY、SGE/SHFE升贴水 when available. Explain what would invalidate the baseline.
6. `五、季节性因素`: state current seasonal window, historical tendency, weight, and whether it can override the main signal.
7. `六、路径推演`: provide Path A/B/C with probabilities, preconditions, triggers, logic, target/range, intraday rhythm, and confirmation conditions.
8. `七、核心判断`: give the main倾向, probability-ranked range, key levels table, and early-session observation checklist.

Formatting constraints:

- Use concise Chinese Markdown.
- Keep probabilities approximate and ensure A/B/C sum to about 100%.
- Use prices only as analytical reference ranges, not deterministic targets.
- Avoid investment-advice wording such as 建议买入、建议卖出、抄底、逃顶、一定、必然.
- End with: `以上内容仅为市场数据统计分析，不构成任何投资建议。历史数据不代表未来表现。`
