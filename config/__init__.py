"""Configuration loader for the AI Research Employee."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Load environment variables from a local .env file if present.
load_dotenv()

# Root directory of the project (two levels up from this file).
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class SearchSettings:
    """Runtime settings that control how the web search behaves."""

    max_results: int = 3
    include_answer: bool = True
    search_depth: str = "advanced"
    topic: str = "general"


@dataclass
class LLMSettings:
    """Settings for the Gemini language model client."""

    model: str = "gemini-3.5-flash-lite"
    temperature: float = 0.2
    max_tokens: int = 2000
    max_source_chars: int = 12000
    api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY"),
    )


@dataclass
class AnalystSettings:
    """Settings for the ResearchAnalyst agent."""

    dedup_threshold: float = 0.85
    max_sources: int = 10


@dataclass
class ReportSettings:
    """Settings for the PDF report generator."""

    page_size: str = "A4"
    margin_left: float = 25.0
    margin_right: float = 25.0
    margin_top: float = 30.0
    margin_bottom: float = 30.0
    title_font_size: int = 28
    heading1_font_size: int = 18
    heading2_font_size: int = 14
    heading3_font_size: int = 12
    body_font_size: int = 10
    chart_width: int = 480
    chart_height: int = 320
    chart_dpi: int = 150


@dataclass
class Settings:
    """Top-level application settings."""

    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", ""))
    password_reset_secret: str = field(default_factory=lambda: os.getenv("PASSWORD_RESET_SECRET", ""))
    search: SearchSettings = field(default_factory=SearchSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    analyst: AnalystSettings = field(default_factory=AnalystSettings)
    report: ReportSettings = field(default_factory=ReportSettings)


def load_settings(path: Path | None = None) -> Settings:
    """Load settings from the YAML config file and environment.

    Args:
        path: Optional override for the config file location.

    Returns:
        A fully populated :class:`Settings` instance.
    """
    config_path = path or PROJECT_ROOT / "config" / "settings.yaml"
    search_settings = SearchSettings()
    llm_settings = LLMSettings()
    analyst_settings = AnalystSettings()
    report_settings = ReportSettings()

    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        search_data = data.get("search", {})
        search_settings = SearchSettings(
            max_results=int(search_data.get("max_results", 3)),
            include_answer=bool(search_data.get("include_answer", True)),
            search_depth=str(search_data.get("search_depth", "advanced")),
            topic=str(search_data.get("topic", "general")),
        )
        llm_data = data.get("llm", {})
        llm_settings = LLMSettings(
            model=str(llm_data.get("model", "gemini-3.5-flash-lite")),
            temperature=float(llm_data.get("temperature", 0.2)),
            max_tokens=int(llm_data.get("max_tokens", 2000)),
            max_source_chars=int(llm_data.get("max_source_chars", 12000)),
            api_key=os.getenv("GEMINI_API_KEY"),
        )
        analyst_data = data.get("analyst", {})
        analyst_settings = AnalystSettings(
            dedup_threshold=float(analyst_data.get("dedup_threshold", 0.85)),
            max_sources=int(analyst_data.get("max_sources", 10)),
        )
        report_data = data.get("report", {})
        report_settings = ReportSettings(
            page_size=str(report_data.get("page_size", "A4")),
            margin_left=float(report_data.get("margin_left", 25)),
            margin_right=float(report_data.get("margin_right", 25)),
            margin_top=float(report_data.get("margin_top", 30)),
            margin_bottom=float(report_data.get("margin_bottom", 30)),
            title_font_size=int(report_data.get("title_font_size", 28)),
            heading1_font_size=int(report_data.get("heading1_font_size", 18)),
            heading2_font_size=int(report_data.get("heading2_font_size", 14)),
            heading3_font_size=int(report_data.get("heading3_font_size", 12)),
            body_font_size=int(report_data.get("body_font_size", 10)),
            chart_width=int(report_data.get("chart_width", 480)),
            chart_height=int(report_data.get("chart_height", 320)),
            chart_dpi=int(report_data.get("chart_dpi", 150)),
        )

    tavily_api_key = os.getenv("TAVILY_API_KEY", "")
    password_reset_secret = os.getenv("PASSWORD_RESET_SECRET", "")

    if not password_reset_secret:
        raise RuntimeError(
            "PASSWORD_RESET_SECRET environment variable is not set. "
            "This is required for password reset functionality. "
            "Set it in your .env file or environment variables."
        )

    return Settings(
        tavily_api_key=tavily_api_key,
        password_reset_secret=password_reset_secret,
        search=search_settings,
        llm=llm_settings,
        analyst=analyst_settings,
        report=report_settings,
    )
