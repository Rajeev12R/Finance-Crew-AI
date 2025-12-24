"""
Market Researcher Agent - Gathers news, tweets, and financial updates
"""
from typing import Dict, Any, List
from .base_agent import BaseAgent, AgentResponse
from tools.news_tools import NewsTools
from tools.stock_tools import StockDataTool
from rich.console import Console
from rich.panel import Panel

console = Console()


class MarketResearcherAgent(BaseAgent):
    """
    Agent responsible for gathering market intelligence:
    - Latest news about stocks
    - Market trends
    - Social media sentiment (simulated)
    - Financial updates
    """

    def __init__(self, llm=None, verbose: bool = True):
        super().__init__(
            name="Alex Market",
            role="Senior Market Research Analyst",
            goal="Gather comprehensive market intelligence and identify key trends and news that could impact stock performance",
            backstory="""You are a veteran market researcher with 15 years of experience 
            at top investment banks. You have an exceptional ability to filter noise from 
            signal, identifying the news and trends that truly matter for investment decisions. 
            Your research has helped clients avoid major losses and capture significant gains.""",
            llm=llm,
            verbose=verbose
        )

        # Initialize tools
        self.news_tool = NewsTools()
        self.stock_tool = StockDataTool()

    def execute(self, task: Dict[str, Any]) -> AgentResponse:
        """
        Execute market research task

        Args:
            task: Dictionary containing:
                - symbol: Stock symbol to research
                - research_type: 'stock_specific', 'market_overview', or 'both'

        Returns:
            AgentResponse with research findings
        """
        symbol = task.get("symbol", "").upper()
        research_type = task.get("research_type", "both")

        self.log(f"🔍 Starting market research for {symbol}...", "green")

        results = {
            "symbol": symbol,
            "stock_news": [],
            "market_news": [],
            "company_info": {},
            "social_sentiment": {},
            "analysis_summary": ""
        }

        try:
            # Get company info
            if symbol:
                self.log("📊 Fetching company information...")
                results["company_info"] = self.stock_tool.get_stock_info(symbol)

            # Get stock-specific news
            if research_type in ["stock_specific", "both"] and symbol:
                self.log("📰 Fetching stock-specific news...")
                results["stock_news"] = self.news_tool.get_stock_news(symbol, max_articles=10)

            # Get general market news
            if research_type in ["market_overview", "both"]:
                self.log("🌐 Fetching market overview...")
                results["market_news"] = self.news_tool.get_market_news(max_articles=10)

            # Get social sentiment
            if symbol:
                self.log("📱 Analyzing social sentiment...")
                results["social_sentiment"] = self.news_tool.get_social_sentiment(symbol)

            # Generate analysis using LLM
            if self.llm:
                self.log("🧠 Generating research analysis...")
                results["analysis_summary"] = self._generate_analysis(results)

            self.log("✅ Market research complete!", "green")

            return AgentResponse(
                agent_name=self.name,
                task=f"Market research for {symbol}",
                result=results,
                status="success",
                metadata={
                    "news_count": len(results["stock_news"]) + len(results["market_news"]),
                    "research_type": research_type
                }
            )

        except Exception as e:
            self.log(f"❌ Error during research: {e}", "red")
            return AgentResponse(
                agent_name=self.name,
                task=f"Market research for {symbol}",
                result={"error": str(e)},
                status="error"
            )

    def _generate_analysis(self, research_data: Dict) -> str:
        """Use LLM to generate research analysis"""

        # Format news for LLM
        news_summary = self._format_news_summary(research_data)
        company_summary = self._format_company_summary(research_data.get("company_info", {}))

        prompt = f"""As a senior market research analyst, analyze the following information and provide key insights:

COMPANY INFORMATION:
{company_summary}

RECENT NEWS:
{news_summary}

Please provide:
1. Key themes and trends from the news
2. Potential impact on stock price (positive/negative/neutral)
3. Important events or catalysts to watch
4. Overall market sentiment assessment
5. Risk factors identified

Be specific and actionable in your analysis."""

        try:
            analysis = self.llm.invoke(prompt)
            return analysis
        except Exception as e:
            return f"Analysis generation failed: {e}"

    def _format_news_summary(self, research_data: Dict) -> str:
        """Format news for LLM consumption"""
        news_items = []

        for article in research_data.get("stock_news", [])[:5]:
            news_items.append(f"- {article['title']} ({article['source']})")

        for article in research_data.get("market_news", [])[:5]:
            news_items.append(f"- {article['title']} ({article['source']})")

        return "\n".join(news_items) if news_items else "No recent news available."

    def _format_company_summary(self, company_info: Dict) -> str:
        """Format company info for LLM consumption"""
        if not company_info or "error" in company_info:
            return "Company information not available."

        return f"""
Company: {company_info.get('name', 'N/A')}
Symbol: {company_info.get('symbol', 'N/A')}
Sector: {company_info.get('sector', 'N/A')}
Industry: {company_info.get('industry', 'N/A')}
Current Price: ${company_info.get('current_price', 0):.2f}
Change: {company_info.get('price_change_pct', 0):.2f}%
Market Cap: ${company_info.get('market_cap', 0):,.0f}
P/E Ratio: {company_info.get('pe_ratio', 'N/A')}
52-Week High: ${company_info.get('fifty_two_week_high', 0):.2f}
52-Week Low: ${company_info.get('fifty_two_week_low', 0):.2f}
"""

    def get_formatted_report(self, response: AgentResponse) -> str:
        """Format research results as a readable report"""
        if response.status == "error":
            return f"❌ Research failed: {response.result.get('error', 'Unknown error')}"

        data = response.result
        report = f"""
╔══════════════════════════════════════════════════════════════════╗
║                    📰 MARKET RESEARCH REPORT                      ║
║                    Symbol: {data['symbol']:^30}                  ║
╚══════════════════════════════════════════════════════════════════╝

📊 COMPANY OVERVIEW
{'=' * 60}
"""

        info = data.get("company_info", {})
        if info and "error" not in info:
            report += f"""
  Company: {info.get('name', 'N/A')}
  Sector: {info.get('sector', 'N/A')} | Industry: {info.get('industry', 'N/A')}
  Current Price: ${info.get('current_price', 0):.2f} ({info.get('price_change_pct', 0):+.2f}%)
  Market Cap: ${info.get('market_cap', 0):,.0f}
"""

        report += f"""
📰 RECENT NEWS ({len(data.get('stock_news', []))} articles)
{'=' * 60}
"""

        for i, article in enumerate(data.get('stock_news', [])[:5], 1):
            report += f"""
  {i}. {article['title'][:70]}...
     Source: {article['source']} | {article.get('published', 'N/A')}
"""

        if data.get("analysis_summary"):
            report += f"""
🧠 ANALYST INSIGHTS
{'=' * 60}
{data['analysis_summary']}
"""

        return report