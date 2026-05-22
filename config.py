import os
import logging
from dotenv import load_dotenv

load_dotenv()

# ── Logging ───────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = os.getenv("LOG_FILE", "logs/gold_analyzer.log")
os.makedirs(os.path.dirname(LOG_FILE) if os.path.dirname(LOG_FILE) else "logs", exist_ok=True)

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
    ],
)

# ── LLM Provider ────────────────────────────────────────────────────────
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "anthropic")  # "anthropic" | "deepseek" | "openai" | "gpt"
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL: str = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514")
DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL: str = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro")
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-5.5")

DATA_SOURCE: str = os.getenv("DATA_SOURCE", "mock")

WIND_USERNAME: str = os.getenv("WIND_USERNAME", "")
TQ_USERNAME: str = os.getenv("TQ_USERNAME", "")
TQ_PASSWORD: str = os.getenv("TQ_PASSWORD", "")
FRED_API_KEY: str = os.getenv("FRED_API_KEY", "")

CACHE_DIR: str = "data/cache"
REPORTS_DIR: str = "data/reports"
CHROMA_DIR: str = "data/chroma"

CACHE_TTL: dict = {
    "price": 6 * 3600,
    "macro": 24 * 3600,
    "cot": 7 * 24 * 3600,
    "report": 30 * 24 * 3600,
}

SYNTHESIS_WEIGHTS: dict = {
    "technical": 0.30,
    "macro": 0.30,
    "flow": 0.25,
    "season": 0.15,
}

SIGNAL_PRIORITY: dict = {
    "macro": 3,
    "flow": 2,
    "technical": 1,
    "season": 0,
}

DCA_SCORE_THRESHOLDS: dict = {
    "accelerated": 7.0,   # score >= 7.0 → 1.2x
    "standard": 5.5,      # score >= 5.5 → 1.0x
    "cautious": 4.0,      # score >= 4.0 → 0.85x
}                          # score < 4.0  → 0.7x
