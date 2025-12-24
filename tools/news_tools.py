"""
News and Social Media Tools - Fetches financial news and updates
"""
import requests
from bs4 import BeautifulSoup
import feedparser
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import re
from rich.console import Console

console = Console()


@dataclass
class NewsArticle:
    """Container for news article"""
    title: str
    source: str
    url: str
    published: datetime
    summary: str
    sentiment: Optional[str] = None


class NewsTools:
    """
    Tools for fetching financial news from various free sources
    """

    # Free RSS feeds for financial news
    RSS_FEEDS = {
        "yahoo_finance": "https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US",
        "google_news": "https://news.google.com/rss/search?q={symbol}+stock&hl=en-US&gl=US&ceid=US:en",
        "investing": "https://www.investing.com/rss/news_25.rss",
        "marketwatch": "https://feeds.marketwatch.com/marketwatch/topstories/",
        "cnbc": "https://www.cnbc.com/id/10001147/device/rss/rss.html",
    }

    def __init__(self):
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }

    def get_stock_news(
            self,
            symbol: str,
            max_articles: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Get news articles for a specific stock

        Args:
            symbol: Stock ticker symbol
            max_articles: Maximum number of articles to fetch

        Returns:
            List of news articles
        """
        articles = []

        # Try Yahoo Finance RSS
        try:
            yahoo_url = self.RSS_FEEDS["yahoo_finance"].format(symbol=symbol)
            feed = feedparser.parse(yahoo_url)

            for entry in feed.entries[:max_articles]:
                article = {
                    "title": entry.get("title", ""),
                    "source": "Yahoo Finance",
                    "url": entry.get("link", ""),
                    "published": entry.get("published", ""),
                    "summary": self._clean_html(entry.get("summary", "")),
                }
                articles.append(article)

        except Exception as e:
            console.print(f"[yellow]⚠️ Yahoo Finance RSS error: {e}[/yellow]")

        # Try Google News RSS
        try:
            google_url = self.RSS_FEEDS["google_news"].format(symbol=symbol)
            feed = feedparser.parse(google_url)

            for entry in feed.entries[:max_articles]:
                article = {
                    "title": entry.get("title", ""),
                    "source": entry.get("source", {}).get("title", "Google News"),
                    "url": entry.get("link", ""),
                    "published": entry.get("published", ""),
                    "summary": self._clean_html(entry.get("summary", "")),
                }
                articles.append(article)

        except Exception as e:
            console.print(f"[yellow]⚠️ Google News RSS error: {e}[/yellow]")

        console.print(f"[green]📰 Found {len(articles)} news articles for {symbol}[/green]")
        return articles[:max_articles]

    def get_market_news(self, max_articles: int = 15) -> List[Dict[str, Any]]:
        """Get general market news"""
        articles = []

        for source_name, url in [
            ("MarketWatch", self.RSS_FEEDS["marketwatch"]),
            ("CNBC", self.RSS_FEEDS["cnbc"]),
        ]:
            try:
                feed = feedparser.parse(url)

                for entry in feed.entries[:5]:
                    article = {
                        "title": entry.get("title", ""),
                        "source": source_name,
                        "url": entry.get("link", ""),
                        "published": entry.get("published", ""),
                        "summary": self._clean_html(entry.get("summary", ""))[:500],
                    }
                    articles.append(article)

            except Exception as e:
                console.print(f"[yellow]⚠️ {source_name} RSS error: {e}[/yellow]")

        return articles[:max_articles]

    def scrape_yahoo_finance(self, symbol: str) -> Dict[str, Any]:
        """
        Scrape additional data from Yahoo Finance page
        """
        try:
            url = f"https://finance.yahoo.com/quote/{symbol}"
            response = requests.get(url, headers=self.headers, timeout=10)
            soup = BeautifulSoup(response.content, "html.parser")

            # Extract various data points
            data = {
                "symbol": symbol,
                "scraped_at": datetime.now().isoformat(),
            }

            # Try to get analyst recommendations
            try:
                rec_url = f"https://finance.yahoo.com/quote/{symbol}/analysis"
                rec_response = requests.get(rec_url, headers=self.headers, timeout=10)
                rec_soup = BeautifulSoup(rec_response.content, "html.parser")
                # Parse recommendations...
                data["analyst_data"] = "Available"
            except:
                data["analyst_data"] = "Not available"

            return data

        except Exception as e:
            return {"error": str(e)}

    def get_social_sentiment(self, symbol: str) -> Dict[str, Any]:
        """
        Get social media sentiment (simulated - would need API keys for real data)
        Note: For real implementation, you'd use Twitter API, Reddit API, etc.
        """
        # This is a placeholder - real implementation would require API access
        console.print(
            f"[yellow]📱 Social sentiment analysis for {symbol} "
            "(simulated - requires API keys for real data)[/yellow]"
        )

        return {
            "symbol": symbol,
            "note": "For real social sentiment, integrate Twitter/Reddit APIs",
            "placeholder_sentiment": "neutral",
            "data_source": "placeholder"
        }

    def search_news(
            self,
            query: str,
            max_results: int = 10
    ) -> List[Dict[str, Any]]:
        """Search for news with a custom query"""
        try:
            url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
            feed = feedparser.parse(url)

            articles = []
            for entry in feed.entries[:max_results]:
                article = {
                    "title": entry.get("title", ""),
                    "source": entry.get("source", {}).get("title", "Unknown"),
                    "url": entry.get("link", ""),
                    "published": entry.get("published", ""),
                    "summary": self._clean_html(entry.get("summary", "")),
                }
                articles.append(article)

            return articles

        except Exception as e:
            console.print(f"[red]❌ Search error: {e}[/red]")
            return []

    def _clean_html(self, html_text: str) -> str:
        """Remove HTML tags from text"""
        clean = re.sub(r'<[^>]+>', '', html_text)
        clean = re.sub(r'\s+', ' ', clean)
        return clean.strip()

    def format_news_for_agent(
            self,
            articles: List[Dict[str, Any]]
    ) -> str:
        """Format news articles as text for agent consumption"""
        if not articles:
            return "No news articles found."

        formatted = "📰 Latest News:\n" + "=" * 50 + "\n\n"

        for i, article in enumerate(articles, 1):
            formatted += f"{i}. **{article['title']}**\n"
            formatted += f"   Source: {article['source']}\n"
            formatted += f"   Published: {article['published']}\n"
            if article.get('summary'):
                formatted += f"   Summary: {article['summary'][:200]}...\n"
            formatted += f"   URL: {article['url']}\n"
            formatted += "\n"

        return formatted