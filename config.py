"""
Configuration file for Financial Analysis Agent Crew
"""
import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


@dataclass
class HuggingFaceConfig:
    """Hugging Face model configuration"""
    api_token: str = os.getenv("HUGGINGFACE_API_TOKEN", "")

    # Free models that work well for this use case
    model_options = {
        "mistral": "mistralai/Mistral-7B-Instruct-v0.2",
        "llama": "meta-llama/Llama-2-7b-chat-hf",
        "zephyr": "HuggingFaceH4/zephyr-7b-beta",
        "falcon": "tiiuae/falcon-7b-instruct",
        "phi": "microsoft/phi-2",
    }

    default_model: str = "HuggingFaceH4/zephyr-7b-beta"
    temperature: float = 0.7
    max_tokens: int = 2048


@dataclass
class DataConfig:
    """Data fetching configuration"""
    # Stock data settings
    default_period: str = "1y"  # 1 year of data
    default_interval: str = "1d"  # daily data

    # News settings
    news_sources: list = None
    max_news_articles: int = 10

    def __post_init__(self):
        if self.news_sources is None:
            self.news_sources = [
                "https://feeds.finance.yahoo.com/rss/2.0/headline",
                "https://www.investing.com/rss/news.rss",
            ]


@dataclass
class AgentConfig:
    """Agent behavior configuration"""
    verbose: bool = True
    max_iterations: int = 5
    allow_delegation: bool = True


@dataclass
class OutputConfig:
    """Output settings"""
    reports_dir: str = "reports"
    charts_dir: str = "charts"
    report_format: str = "markdown"  # markdown, html, pdf


class Config:
    """Main configuration class"""
    huggingface = HuggingFaceConfig()
    data = DataConfig()
    agent = AgentConfig()
    output = OutputConfig()

    @classmethod
    def setup_directories(cls):
        """Create necessary directories"""
        os.makedirs(cls.output.reports_dir, exist_ok=True)
        os.makedirs(cls.output.charts_dir, exist_ok=True)