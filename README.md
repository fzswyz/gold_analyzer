# Gold Analyzer

Gold Analyzer is a Codex skill and FastAPI app for multi-agent gold market analysis.

It combines:

- Technical analysis
- Macro factor analysis
- Flow and positioning analysis
- Seasonality and event statistics
- Report ingestion helpers
- A local web UI in `static/index.html`

## Run Locally

Install dependencies:

```powershell
pip install -r requirements.txt
```

Start the app:

```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Then open:

```text
http://127.0.0.1:8000/
```

## Configuration

Common environment variables:

```text
DATA_SOURCE=mock
LLM_PROVIDER=openai
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-5.5
```

Supported `DATA_SOURCE` values:

- `mock`
- `free`
- `tqsdk`
- `wind`

Supported `LLM_PROVIDER` values:

- `anthropic`
- `deepseek`
- `openai`
- `gpt`

Do not commit `.env` or API keys.

## Forecast Harness

Forecast-style questions use a fixed report structure:

1. Recent market review
2. Technical indicator matrix
3. Key structure changes
4. Macro and flow signals
5. Seasonality
6. Scenario paths
7. Core judgment

Outputs are market-data analysis only and are not investment advice.
