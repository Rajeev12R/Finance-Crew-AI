"""
Report Writer Agent - Synthesizes all data into professional reports
"""
from typing import Dict, Any, List
from datetime import datetime
from jinja2 import Template
import os
from .base_agent import BaseAgent, AgentResponse
from rich.console import Console

console = Console()


class ReportWriterAgent(BaseAgent):
    """
    Agent responsible for creating professional reports:
    - Synthesizing research and analysis
    - Creating executive summaries
    - Generating formatted reports (Markdown, HTML)
    - Investment recommendations
    """

    def __init__(self, llm=None, verbose: bool = True, output_dir: str = "reports"):
        super().__init__(
            name="Rachel Writer",
            role="Chief Investment Report Writer",
            goal="Synthesize all research and analysis into clear, actionable investment reports that executives can understand and act upon",
            backstory="""You are an award-winning financial writer who has authored reports 
            for Goldman Sachs, Morgan Stanley, and BlackRock. Your reports are known for 
            their clarity, insight, and actionable recommendations. You can take complex 
            financial data and make it accessible to any audience.""",
            llm=llm,
            verbose=verbose
        )

        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def execute(self, task: Dict[str, Any]) -> AgentResponse:
        """
        Execute report writing task

        Args:
            task: Dictionary containing:
                - symbol: Stock symbol
                - research_data: Output from Market Researcher
                - analysis_data: Output from Data Analyst
                - report_format: 'markdown', 'html', or 'both'

        Returns:
            AgentResponse with generated report
        """
        symbol = task.get("symbol", "").upper()
        research_data = task.get("research_data", {})
        analysis_data = task.get("analysis_data", {})
        report_format = task.get("report_format", "markdown")

        self.log(f"📝 Starting report generation for {symbol}...", "green")

        results = {
            "symbol": symbol,
            "executive_summary": "",
            "full_report": "",
            "report_files": [],
            "recommendations": {}
        }

        try:
            # Generate executive summary using LLM
            self.log("🧠 Generating executive summary...")
            results["executive_summary"] = self._generate_executive_summary(
                symbol, research_data, analysis_data
            )

            # Generate investment recommendations
            self.log("💡 Formulating recommendations...")
            results["recommendations"] = self._generate_recommendations(
                symbol, research_data, analysis_data
            )

            # Generate full report
            self.log("📄 Composing full report...")
            results["full_report"] = self._generate_full_report(
                symbol, research_data, analysis_data, results
            )

            # Save reports
            if report_format in ["markdown", "both"]:
                md_path = self._save_markdown_report(symbol, results["full_report"])
                results["report_files"].append(md_path)

            if report_format in ["html", "both"]:
                html_path = self._save_html_report(symbol, results["full_report"])
                results["report_files"].append(html_path)

            self.log("✅ Report generation complete!", "green")

            return AgentResponse(
                agent_name=self.name,
                task=f"Report generation for {symbol}",
                result=results,
                status="success",
                metadata={
                    "report_format": report_format,
                    "files_generated": len(results["report_files"])
                }
            )

        except Exception as e:
            self.log(f"❌ Error generating report: {e}", "red")
            return AgentResponse(
                agent_name=self.name,
                task=f"Report generation for {symbol}",
                result={"error": str(e)},
                status="error"
            )

    def _generate_executive_summary(
            self,
            symbol: str,
            research_data: Dict,
            analysis_data: Dict
    ) -> str:
        """Generate executive summary using LLM"""

        if not self.llm:
            return self._create_basic_summary(symbol, research_data, analysis_data)

        # Prepare context for LLM
        context = self._prepare_context(symbol, research_data, analysis_data)

        prompt = f"""As a chief investment report writer, create a concise executive summary for {symbol}.

DATA CONTEXT:
{context}

Write an executive summary (200-300 words) that includes:
1. Company overview and current position
2. Key highlights from recent news and market sentiment
3. Technical analysis summary (trend, momentum, key levels)
4. Risk/reward assessment
5. Bottom-line investment thesis

Write in a professional, authoritative tone suitable for C-level executives."""

        try:
            summary = self.llm.invoke(prompt)
            return summary
        except Exception as e:
            return self._create_basic_summary(symbol, research_data, analysis_data)

    def _generate_recommendations(
            self,
            symbol: str,
            research_data: Dict,
            analysis_data: Dict
    ) -> Dict[str, Any]:
        """Generate investment recommendations"""

        signals = analysis_data.get("trading_signals", {})
        returns = analysis_data.get("returns_analysis", {})

        # Determine overall recommendation
        overall_signal = signals.get("overall", "NEUTRAL")

        if overall_signal == "BULLISH":
            action = "BUY"
            confidence = "High" if returns.get("sharpe_ratio", 0) > 1 else "Moderate"
        elif overall_signal == "BEARISH":
            action = "SELL"
            confidence = "High" if returns.get("max_drawdown", 0) < -15 else "Moderate"
        else:
            action = "HOLD"
            confidence = "Moderate"

        indicators = analysis_data.get("technical_indicators", {})
        current_price = indicators.get("current_price", 0)

        recommendations = {
            "action": action,
            "confidence": confidence,
            "current_price": current_price,
            "target_price": current_price * (1.10 if action == "BUY" else 0.95 if action == "SELL" else 1.02),
            "stop_loss": current_price * (0.95 if action == "BUY" else 1.05),
            "time_horizon": "3-6 months",
            "risk_level": "High" if returns.get("volatility", 0) > 30 else "Moderate" if returns.get("volatility",
                                                                                                     0) > 15 else "Low",
            "key_catalysts": [],
            "risk_factors": []
        }

        return recommendations

    def _generate_full_report(
            self,
            symbol: str,
            research_data: Dict,
            analysis_data: Dict,
            results: Dict
    ) -> str:
        """Generate the full comprehensive report"""

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Get data components
        stock_info = research_data.get("company_info", {}) or analysis_data.get("stock_info", {})
        indicators = analysis_data.get("technical_indicators", {})
        signals = analysis_data.get("trading_signals", {})
        returns = analysis_data.get("returns_analysis", {})
        recommendations = results.get("recommendations", {})
        news = research_data.get("stock_news", [])

        report = f"""
# 📊 Comprehensive Stock Analysis Report
## {stock_info.get('name', symbol)} ({symbol})

---

**Report Generated:** {timestamp}  
**Analysis Period:** 1 Year  
**Report Type:** Comprehensive Financial Analysis

---

## 📋 Executive Summary

{results.get('executive_summary', 'Executive summary not available.')}

---

## 🏢 Company Overview

| Metric | Value |
|--------|-------|
| **Company Name** | {stock_info.get('name', 'N/A')} |
| **Symbol** | {symbol} |
| **Sector** | {stock_info.get('sector', 'N/A')} |
| **Industry** | {stock_info.get('industry', 'N/A')} |
| **Market Cap** | ${stock_info.get('market_cap', 0):,.0f} |
| **P/E Ratio** | {stock_info.get('pe_ratio', 'N/A')} |
| **Dividend Yield** | {stock_info.get('dividend_yield', 'N/A')} |

---

## 💹 Price Analysis

### Current Position

| Metric | Value | Status |
|--------|-------|--------|
| **Current Price** | ${indicators.get('current_price', 0):.2f} | |
| **vs SMA 20** | ${indicators.get('sma_20', 0):.2f} | {'🟢 Above' if indicators.get('above_sma_20') else '🔴 Below'} |
| **vs SMA 50** | ${indicators.get('sma_50', 0):.2f} | {'🟢 Above' if indicators.get('above_sma_50') else '🔴 Below'} |
| **vs SMA 200** | ${indicators.get('sma_200', 0):.2f} | {'🟢 Above' if indicators.get('above_sma_200') else '🔴 Below'} |
| **52-Week High** | ${stock_info.get('fifty_two_week_high', 0):.2f} | |
| **52-Week Low** | ${stock_info.get('fifty_two_week_low', 0):.2f} | |

---

## 🔄 Technical Indicators

### Momentum Indicators

| Indicator | Value | Signal |
|-----------|-------|--------|
| **RSI (14)** | {indicators.get('rsi', 0):.2f} | {signals.get('rsi', 'N/A')} |
| **MACD** | {indicators.get('macd', 0):.4f} | {signals.get('macd', 'N/A')} |
| **Stochastic K** | {indicators.get('stoch_k', 0):.2f} | |

### Volatility Indicators

| Indicator | Value |
|-----------|-------|
| **ATR** | ${indicators.get('atr', 0):.2f} |
| **Bollinger Upper** | ${indicators.get('bollinger_upper', 0):.2f} |
| **Bollinger Middle** | ${indicators.get('bollinger_middle', 0):.2f} |
| **Bollinger Lower** | ${indicators.get('bollinger_lower', 0):.2f} |

---

## 💰 Performance Metrics

| Metric | Value |
|--------|-------|
| **Daily Return** | {returns.get('daily_return', 0):.2f}% |
| **Weekly Return** | {returns.get('weekly_return', 'N/A')}% |
| **Monthly Return** | {returns.get('monthly_return', 'N/A')}% |
| **YTD Return** | {returns.get('ytd_return', 0):.2f}% |
| **Annualized Volatility** | {returns.get('volatility', 0):.2f}% |
| **Sharpe Ratio** | {returns.get('sharpe_ratio', 0):.2f} |
| **Max Drawdown** | {returns.get('max_drawdown', 0):.2f}% |

---

## 📍 Key Price Levels

### Support Levels
{self._format_levels(analysis_data.get('support_resistance', {}).get('support', []))}

### Resistance Levels
{self._format_levels(analysis_data.get('support_resistance', {}).get('resistance', []))}

---

## 🚦 Trading Signals Summary

| Signal Type | Reading |
|-------------|---------|
| **RSI Signal** | {signals.get('rsi', 'N/A')} |
| **MACD Signal** | {signals.get('macd', 'N/A')} |
| **Moving Average Trend** | {signals.get('ma_trend', 'N/A')} |
| **Bollinger Signal** | {signals.get('bollinger', 'N/A')} |
| **Volume Signal** | {signals.get('volume', 'N/A')} |

### ⭐ Overall Technical Signal: **{signals.get('overall', 'NEUTRAL')}**

---

## 📰 Recent News Highlights

"""
        # Add news items
        for i, article in enumerate(news[:5], 1):
            report += f"{i}. **{article.get('title', 'N/A')}**\n"
            report += f"   - Source: {article.get('source', 'N/A')}\n"
            report += f"   - Published: {article.get('published', 'N/A')}\n\n"

        report += f"""
---

## 💡 Investment Recommendation

### Action: **{recommendations.get('action', 'HOLD')}**

| Parameter | Value |
|-----------|-------|
| **Confidence Level** | {recommendations.get('confidence', 'Moderate')} |
| **Current Price** | ${recommendations.get('current_price', 0):.2f} |
| **Target Price** | ${recommendations.get('target_price', 0):.2f} |
| **Stop Loss** | ${recommendations.get('stop_loss', 0):.2f} |
| **Time Horizon** | {recommendations.get('time_horizon', '3-6 months')} |
| **Risk Level** | {recommendations.get('risk_level', 'Moderate')} |

---

## ⚠️ Risk Disclaimer

This report is for informational purposes only and should not be considered as financial advice. 
Past performance does not guarantee future results. Always conduct your own research and consult 
with a qualified financial advisor before making investment decisions.

---

## 📊 Charts Reference

Charts have been generated and saved to the `charts/` directory:
- Price chart with moving averages
- Technical analysis chart
- Candlestick chart

---

*Report generated by Financial Analysis Agent Crew*
*Powered by AI and Open-Source Tools*
"""

        return report

    def _format_levels(self, levels: List[float]) -> str:
        """Format price levels as a list"""
        if not levels:
            return "- No significant levels identified\n"
        return "\n".join([f"- ${level:.2f}" for level in levels[:5]])

    def _prepare_context(
            self,
            symbol: str,
            research_data: Dict,
            analysis_data: Dict
    ) -> str:
        """Prepare context string for LLM"""

        stock_info = research_data.get("company_info", {}) or analysis_data.get("stock_info", {})
        indicators = analysis_data.get("technical_indicators", {})
        signals = analysis_data.get("trading_signals", {})

        context = f"""
STOCK: {symbol}
COMPANY: {stock_info.get('name', 'N/A')}
SECTOR: {stock_info.get('sector', 'N/A')}
CURRENT PRICE: ${indicators.get('current_price', 0):.2f}
MARKET CAP: ${stock_info.get('market_cap', 0):,.0f}

TECHNICAL SIGNALS:
- RSI: {indicators.get('rsi', 0):.2f}
- MACD: {signals.get('macd', 'N/A')}
- Overall Signal: {signals.get('overall', 'NEUTRAL')}

RECENT NEWS SUMMARY:
"""
        for article in research_data.get("stock_news", [])[:3]:
            context += f"- {article.get('title', 'N/A')}\n"

        return context

    def _create_basic_summary(
            self,
            symbol: str,
            research_data: Dict,
            analysis_data: Dict
    ) -> str:
        """Create a basic summary without LLM"""

        signals = analysis_data.get("trading_signals", {})
        stock_info = research_data.get("company_info", {}) or analysis_data.get("stock_info", {})

        return f"""
{symbol} ({stock_info.get('name', 'Unknown Company')}) is currently showing a {signals.get('overall', 'NEUTRAL')} 
technical outlook. The stock is trading at ${analysis_data.get('technical_indicators', {}).get('current_price', 0):.2f}
with {signals.get('rsi', 'neutral')} momentum indicators. Volume analysis shows {signals.get('volume', 'normal')} 
trading activity. Key moving averages suggest a {signals.get('ma_trend', 'mixed')} trend.
"""

    def _save_markdown_report(self, symbol: str, report: str) -> str:
        """Save report as Markdown file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{symbol}_report_{timestamp}.md"
        filepath = os.path.join(self.output_dir, filename)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report)

        self.log(f"📄 Markdown report saved: {filepath}", "green")
        return filepath

    def _save_html_report(self, symbol: str, report: str) -> str:
        """Save report as HTML file"""
        import markdown

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{symbol}_report_{timestamp}.html"
        filepath = os.path.join(self.output_dir, filename)

        # Convert Markdown to HTML
        html_content = markdown.markdown(report, extensions=['tables', 'fenced_code'])

        # Wrap in HTML template
        html_template = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{symbol} Analysis Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
            color: #333;
        }}
        h1 {{ color: #1a73e8; border-bottom: 3px solid #1a73e8; padding-bottom: 10px; }}
        h2 {{ color: #34a853; margin-top: 30px; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
            background: white;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{ background-color: #1a73e8; color: white; }}
        tr:hover {{ background-color: #f5f5f5; }}
        code {{ background: #e8e8e8; padding: 2px 6px; border-radius: 4px; }}
        .container {{ background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
    </style>
</head>
<body>
    <div class="container">
        {html_content}
    </div>
</body>
</html>
"""

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html_template)

        self.log(f"🌐 HTML report saved: {filepath}", "green")
        return filepath