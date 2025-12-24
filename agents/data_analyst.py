"""
Data Analyst Agent - Analyzes stock data and calculates KPIs
"""
from typing import Dict, Any, List
import pandas as pd
from .base_agent import BaseAgent, AgentResponse
from tools.stock_tools import StockDataTool
from tools.analysis_tools import TechnicalAnalysisTool
from tools.chart_tools import ChartTools
from rich.console import Console

console = Console()


class DataAnalystAgent(BaseAgent):
    """
    Agent responsible for quantitative analysis:
    - Historical price data analysis
    - Technical indicators
    - KPI calculations
    - Chart generation
    - Statistical analysis
    """

    def __init__(self, llm=None, verbose: bool = True):
        super().__init__(
            name="Dana Quant",
            role="Senior Quantitative Analyst",
            goal="Perform comprehensive quantitative analysis including technical indicators, statistical metrics, and performance KPIs",
            backstory="""You are a quantitative analyst with a Ph.D. in Financial Engineering 
            from MIT. You've developed proprietary trading algorithms that have consistently 
            outperformed the market. Your analysis is rigorous, data-driven, and trusted by 
            hedge funds worldwide.""",
            llm=llm,
            verbose=verbose
        )

        # Initialize tools
        self.stock_tool = StockDataTool()
        self.analysis_tool = TechnicalAnalysisTool()
        self.chart_tool = ChartTools()

    def execute(self, task: Dict[str, Any]) -> AgentResponse:
        """
        Execute data analysis task

        Args:
            task: Dictionary containing:
                - symbol: Stock symbol to analyze
                - period: Data period (default: '1y')
                - generate_charts: Whether to generate charts (default: True)

        Returns:
            AgentResponse with analysis results
        """
        symbol = task.get("symbol", "").upper()
        period = task.get("period", "1y")
        generate_charts = task.get("generate_charts", True)

        self.log(f"📈 Starting quantitative analysis for {symbol}...", "green")

        results = {
            "symbol": symbol,
            "stock_info": {},
            "historical_data": None,
            "technical_indicators": {},
            "trading_signals": {},
            "returns_analysis": {},
            "support_resistance": {},
            "charts": [],
            "analysis_summary": ""
        }

        try:
            # Get stock info
            self.log("📊 Fetching stock information...")
            results["stock_info"] = self.stock_tool.get_stock_info(symbol)

            # Get historical data
            self.log(f"📅 Fetching {period} historical data...")
            df = self.stock_tool.get_historical_data(symbol, period=period)

            if df.empty:
                raise ValueError(f"No historical data available for {symbol}")

            results["historical_data"] = df
            results["data_points"] = len(df)

            # Calculate technical indicators
            self.log("🔢 Calculating technical indicators...")
            results["technical_indicators"] = self.analysis_tool.calculate_all_indicators(df)

            # Get trading signals
            self.log("🚦 Generating trading signals...")
            results["trading_signals"] = self.analysis_tool.get_trading_signals(
                results["technical_indicators"]
            )

            # Calculate returns
            self.log("💰 Calculating returns and risk metrics...")
            results["returns_analysis"] = self.analysis_tool.calculate_returns(df)

            # Find support/resistance levels
            self.log("📍 Identifying support and resistance levels...")
            results["support_resistance"] = self.analysis_tool.support_resistance_levels(df)

            # Generate charts
            if generate_charts:
                self.log("📊 Generating charts...")
                results["charts"] = self._generate_charts(symbol, df, results["technical_indicators"])

            # Generate analysis using LLM
            if self.llm:
                self.log("🧠 Generating analysis summary...")
                results["analysis_summary"] = self._generate_analysis(results)

            self.log("✅ Quantitative analysis complete!", "green")

            # Clean up - don't include DataFrame in result (not JSON serializable)
            results["historical_data"] = {
                "start_date": str(df.index[0]) if hasattr(df.index[0], 'strftime') else str(df.iloc[0].get('date', '')),
                "end_date": str(df.index[-1]) if hasattr(df.index[-1], 'strftime') else str(
                    df.iloc[-1].get('date', '')),
                "data_points": len(df)
            }

            return AgentResponse(
                agent_name=self.name,
                task=f"Quantitative analysis for {symbol}",
                result=results,
                status="success",
                metadata={
                    "period": period,
                    "indicators_calculated": len(results["technical_indicators"]),
                    "charts_generated": len(results["charts"])
                }
            )

        except Exception as e:
            self.log(f"❌ Error during analysis: {e}", "red")
            return AgentResponse(
                agent_name=self.name,
                task=f"Quantitative analysis for {symbol}",
                result={"error": str(e)},
                status="error"
            )

    def _generate_charts(
            self,
            symbol: str,
            df: pd.DataFrame,
            indicators: Dict
    ) -> List[str]:
        """Generate all charts"""
        charts = []

        try:
            # Price chart with volume
            chart_path = self.chart_tool.create_price_chart(df, symbol)
            if chart_path:
                charts.append(chart_path)

            # Technical analysis chart
            chart_path = self.chart_tool.create_technical_chart(df, symbol, indicators)
            if chart_path:
                charts.append(chart_path)

            # Candlestick chart (last 60 days)
            chart_path = self.chart_tool.create_candlestick_chart(df, symbol)
            if chart_path:
                charts.append(chart_path)

        except Exception as e:
            self.log(f"⚠️ Error generating charts: {e}", "yellow")

        return charts

    def _generate_analysis(self, analysis_data: Dict) -> str:
        """Use LLM to generate analysis summary"""

        formatted_data = self.analysis_tool.format_analysis_for_agent(
            analysis_data["technical_indicators"],
            analysis_data["trading_signals"],
            analysis_data["returns_analysis"]
        )

        prompt = f"""As a senior quantitative analyst, interpret the following technical analysis data and provide actionable insights:

{formatted_data}

SUPPORT LEVELS: {analysis_data.get('support_resistance', {}).get('support', [])}
RESISTANCE LEVELS: {analysis_data.get('support_resistance', {}).get('resistance', [])}

Please provide:
1. Technical outlook (bullish/bearish/neutral) with reasoning
2. Key price levels to watch
3. Momentum analysis
4. Risk assessment based on volatility
5. Short-term and medium-term price targets
6. Recommended trading strategy

Be quantitative and specific in your analysis."""

        try:
            analysis = self.llm.invoke(prompt)
            return analysis
        except Exception as e:
            return f"Analysis generation failed: {e}"

    def get_formatted_report(self, response: AgentResponse) -> str:
        """Format analysis results as a readable report"""
        if response.status == "error":
            return f"❌ Analysis failed: {response.result.get('error', 'Unknown error')}"

        data = response.result
        indicators = data.get("technical_indicators", {})
        signals = data.get("trading_signals", {})
        returns = data.get("returns_analysis", {})

        report = f"""
╔══════════════════════════════════════════════════════════════════╗
║                  📊 QUANTITATIVE ANALYSIS REPORT                  ║
║                    Symbol: {data['symbol']:^30}                  ║
╚══════════════════════════════════════════════════════════════════╝

💹 PRICE ANALYSIS
{'=' * 60}
  Current Price: ${indicators.get('current_price', 0):.2f}
  SMA 20:  ${indicators.get('sma_20', 0):.2f}  {'✓ Above' if indicators.get('above_sma_20') else '✗ Below'}
  SMA 50:  ${indicators.get('sma_50', 0):.2f}  {'✓ Above' if indicators.get('above_sma_50') else '✗ Below'}
  SMA 200: ${indicators.get('sma_200', 0):.2f} {'✓ Above' if indicators.get('above_sma_200') else '✗ Below'}

🔄 MOMENTUM INDICATORS
{'=' * 60}
  RSI (14):       {indicators.get('rsi', 0):.2f}  [{signals.get('rsi', 'N/A')}]
  MACD:           {indicators.get('macd', 0):.4f}
  MACD Signal:    {indicators.get('macd_signal', 0):.4f}
  Stochastic K:   {indicators.get('stoch_k', 0):.2f}

📉 VOLATILITY
{'=' * 60}
  ATR:            ${indicators.get('atr', 0):.2f}
  Bollinger Upper: ${indicators.get('bollinger_upper', 0):.2f}
  Bollinger Lower: ${indicators.get('bollinger_lower', 0):.2f}

💰 RETURNS & RISK
{'=' * 60}
  Daily Return:    {returns.get('daily_return', 0):.2f}%
  Weekly Return:   {returns.get('weekly_return', 'N/A')}%
  Monthly Return:  {returns.get('monthly_return', 'N/A')}%
  YTD Return:      {returns.get('ytd_return', 0):.2f}%
  Volatility:      {returns.get('volatility', 0):.2f}%
  Sharpe Ratio:    {returns.get('sharpe_ratio', 0):.2f}
  Max Drawdown:    {returns.get('max_drawdown', 0):.2f}%

📍 KEY LEVELS
{'=' * 60}
  Resistance: {data.get('support_resistance', {}).get('resistance', [])}
  Support:    {data.get('support_resistance', {}).get('support', [])}

🚦 TRADING SIGNALS
{'=' * 60}
  RSI Signal:      {signals.get('rsi', 'N/A')}
  MACD Signal:     {signals.get('macd', 'N/A')}
  MA Trend:        {signals.get('ma_trend', 'N/A')}
  Bollinger:       {signals.get('bollinger', 'N/A')}
  Volume:          {signals.get('volume', 'N/A')}

  ⭐ OVERALL SIGNAL: {signals.get('overall', 'N/A')}

📊 CHARTS GENERATED: {len(data.get('charts', []))}
{'=' * 60}
"""
        for chart in data.get('charts', []):
            report += f"  📈 {chart}\n"

        if data.get("analysis_summary"):
            report += f"""
🧠 ANALYST INSIGHTS
{'=' * 60}
{data['analysis_summary']}
"""

        return report