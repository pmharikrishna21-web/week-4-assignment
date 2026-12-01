import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    model: str = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
    api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    mock_llm: bool = os.getenv("MOCK_LLM", "0") == "1" or not os.getenv("ANTHROPIC_API_KEY")
    docs_dir: str = os.getenv("DOCS_DIR", "data/docs")
    top_k: int = int(os.getenv("TOP_K", "4"))
    daily_budget_usd: float = float(os.getenv("DAILY_BUDGET_USD", "0"))
    grounding_threshold: float = float(os.getenv("GROUNDING_THRESHOLD", "0.25"))
    usage_db: str = os.getenv("USAGE_DB", "usage.db")
    pricing_file: str = os.getenv("PRICING_FILE", "pricing.json")


def get_settings() -> Settings:
    return Settings()
