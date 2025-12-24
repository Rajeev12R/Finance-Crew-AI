"""
Financial Crew - Orchestrates all agents to generate comprehensive reports
"""
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
import time
import traceback

from agents.market_researcher import MarketResearcherAgent
from agents.data_analyst import DataAnalystAgent
from agents.report_writer import ReportWriterAgent
from models.llm_provider import LLMProvider

console = Console()


class FinancialAnalysisCrew:
    """
    Orchestrates the multi-agent financial analysis workflow

    Workflow:
    1. Market Researcher → Gathers news and market intelligence
    2. Data Analyst → Performs quantitative analysis
    3. Report Writer → Synthesizes everything into a report
    """

    def __init__(
            self,
            llm_provider: Optional[LLMProvider] = None,
            verbose: bool = True
    ):
        self.verbose = verbose
        self.llm = None

        # Initialize LLM
        if llm_provider:
            console.print("[cyan]🔧 Initializing LLM...[/cyan]")
            self.llm = llm_provider.get_llm()

        # Initialize agents
        console.print("[cyan]🤖 Initializing agents...[/cyan]")
        self.market_researcher = MarketResearcherAgent(
            llm=self.llm,
            verbose=verbose
        )
        self.data_analyst = DataAnalystAgent(
            llm=self.llm,
            verbose=verbose
        )
        self.report_writer = ReportWriterAgent(
            llm=self.llm,
            verbose=verbose
        )

        self.agents = [
            self.market_researcher,
            self.data_analyst,
            self.report_writer
        ]

        console.print("[green]✅ Crew initialization complete![/green]")

    def run(
            self,
            symbol: str,
            period: str = "1y",
            research_type: str = "both",
            generate_charts: bool = True,
            report_format: str = "markdown"
    ) -> Dict[str, Any]:
        """
        Execute the complete financial analysis pipeline

        Args:
            symbol: Stock symbol to analyze
            period: Historical data period (default: '1y')
            research_type: 'stock_specific', 'market_overview', or 'both'
            generate_charts: Whether to generate charts
            report_format: 'markdown', 'html', or 'both'

        Returns:
            Dictionary with all results
        """
        console.print(Panel.fit(
            f"[bold cyan]🚀 Starting Financial Analysis for {symbol}[/bold cyan]",
            border_style="cyan"
        ))

        start_time = time.time()
        results: Dict[str, Any] = {
            "symbol": symbol,
            "timestamp": datetime.now().isoformat(),
            "workflow": {},
            "total_time": 0,
            "reports": {}
        }

        try:
            # Step 1: Market Research
            console.print("\n[bold yellow]=== STEP 1: Market Research ===[/bold yellow]")
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                transient=True,
            ) as progress:
                task1 = progress.add_task("[cyan]Gathering market intelligence...", total=None)
                research_task = {
                    "symbol": symbol,
                    "research_type": research_type
                }
                research_response = self.market_researcher.execute(research_task)
                results["workflow"]["market_research"] = research_response.to_dict()
                results["reports"]["market_research"] = self.market_researcher.get_formatted_report(research_response)
                progress.update(task1, completed=True)

            # Display research summary
            if research_response.status == "success":
                console.print("[green]✅ Market research completed successfully![/green]")
                if self.verbose:
                    console.print(Panel.fit(
                        results["reports"]["market_research"],
                        title="📰 Market Research Summary",
                        border_style="blue"
                    ))
            else:
                console.print("[red]❌ Market research failed![/red]")

            # Step 2: Quantitative Analysis
            console.print("\n[bold yellow]=== STEP 2: Quantitative Analysis ===[/bold yellow]")
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                transient=True,
            ) as progress:
                task2 = progress.add_task("[cyan]Analyzing stock data...", total=None)
                analysis_task = {
                    "symbol": symbol,
                    "period": period,
                    "generate_charts": generate_charts
                }
                analysis_response = self.data_analyst.execute(analysis_task)
                results["workflow"]["data_analysis"] = analysis_response.to_dict()
                results["reports"]["data_analysis"] = self.data_analyst.get_formatted_report(analysis_response)
                progress.update(task2, completed=True)

            # Display analysis summary
            if analysis_response.status == "success":
                console.print("[green]✅ Quantitative analysis completed successfully![/green]")
                if self.verbose:
                    console.print(Panel.fit(
                        results["reports"]["data_analysis"],
                        title="📊 Technical Analysis Summary",
                        border_style="green"
                    ))
            else:
                console.print("[red]❌ Quantitative analysis failed![/red]")

            # Step 3: Report Synthesis
            console.print("\n[bold yellow]=== STEP 3: Report Synthesis ===[/bold yellow]")
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                transient=True,
            ) as progress:
                task3 = progress.add_task("[cyan]Synthesizing final report...", total=None)
                report_task = {
                    "symbol": symbol,
                    "research_data": research_response.result if research_response.status == "success" else {},
                    "analysis_data": analysis_response.result if analysis_response.status == "success" else {},
                    "report_format": report_format
                }
                report_response = self.report_writer.execute(report_task)
                results["workflow"]["report_writing"] = report_response.to_dict()
                results["reports"]["final_report"] = report_response.result.get("full_report", "")
                results["final_files"] = report_response.result.get("report_files", [])
                progress.update(task3, completed=True)

            # Display final results
            if report_response.status == "success":
                console.print("[green]✅ Report synthesis completed successfully![/green]")

                # Show executive summary
                if "executive_summary" in report_response.result:
                    console.print(Panel.fit(
                        report_response.result["executive_summary"],
                        title="📋 Executive Summary",
                        border_style="yellow"
                    ))

                # Show recommendations
                recommendations = report_response.result.get("recommendations", {})
                if recommendations:
                    rec_panel = Panel.fit(
                        f"Action: [bold]{recommendations.get('action', 'HOLD')}[/bold]\n"
                        f"Confidence: {recommendations.get('confidence', 'Moderate')}\n"
                        f"Target Price: ${recommendations.get('target_price', 0):.2f}\n"
                        f"Time Horizon: {recommendations.get('time_horizon', '3-6 months')}\n"
                        f"Risk Level: {recommendations.get('risk_level', 'Moderate')}",
                        title="💡 Investment Recommendation",
                        border_style="magenta"
                    )
                    console.print(rec_panel)

            else:
                console.print("[red]❌ Report synthesis failed![/red]")

            # Calculate total time
            end_time = time.time()
            total_time = end_time - start_time
            results["total_time"] = round(total_time, 2)

            # Get charts count
            charts_count = 0
            if analysis_response.status == "success":
                charts_count = len(analysis_response.result.get("charts", []))

            # Get final files list
            final_files = results.get("final_files", [])
            final_files_str = "\n".join([f"• {file}" for file in final_files]) if final_files else "No files generated"

            # Final summary
            console.print(Panel.fit(
                f"[bold green]🎉 Analysis Complete![/bold green]\n\n"
                f"📊 Summary:\n"
                f"• Symbol: {symbol}\n"
                f"• Total Time: {results['total_time']:.2f} seconds\n"
                f"• Reports Generated: {len(final_files)}\n"
                f"• Charts Generated: {charts_count}\n\n"
                f"📁 Output Files:\n{final_files_str}",
                border_style="green"
            ))

            return results

        except Exception as e:
            console.print(f"[red]❌ Error in financial analysis workflow: {e}[/red]")
            console.print(traceback.format_exc())
            return {
                "error": str(e),
                "symbol": symbol,
                "timestamp": datetime.now().isoformat()
            }

    def analyze_multiple_stocks(
            self,
            symbols: List[str],
            period: str = "1y",
            parallel: bool = False
    ) -> Dict[str, Any]:
        """
        Analyze multiple stocks

        Args:
            symbols: List of stock symbols
            period: Historical data period
            parallel: Whether to run analyses in parallel (future feature)

        Returns:
            Dictionary with results for each stock
        """
        results: Dict[str, Any] = {}

        console.print(Panel.fit(
            f"[bold cyan]📈 Analyzing {len(symbols)} stocks[/bold cyan]",
            border_style="cyan"
        ))

        for i, symbol in enumerate(symbols, 1):
            console.print(f"\n[bold yellow]📊 Stock {i}/{len(symbols)}: {symbol}[/bold yellow]")

            try:
                stock_result = self.run(
                    symbol=symbol,
                    period=period,
                    research_type="both",
                    generate_charts=True,
                    report_format="markdown"
                )
                results[symbol] = stock_result

                if "error" not in stock_result:
                    console.print(f"[green]✅ {symbol} analysis complete[/green]")
                else:
                    console.print(f"[red]❌ {symbol} analysis failed[/red]")

            except Exception as e:
                console.print(f"[red]❌ Error analyzing {symbol}: {e}[/red]")
                results[symbol] = {"error": str(e)}

        # Create comparison summary
        successful_analyses = {k: v for k, v in results.items() if "error" not in v}

        if successful_analyses:
            recommendations_list = []
            for symbol, result in successful_analyses.items():
                action = "N/A"
                workflow = result.get("workflow", {})
                report_writing = workflow.get("report_writing", {})
                if report_writing:
                    result_data = report_writing.get("result", {})
                    rec_data = result_data.get("recommendations", {})
                    action = rec_data.get("action", "N/A")
                recommendations_list.append(f"• {symbol}: {action}")

            recommendations_str = "\n".join(recommendations_list)

            console.print(Panel.fit(
                f"[bold]📋 Multiple Analysis Summary[/bold]\n\n"
                f"Stocks Analyzed: {len(symbols)}\n"
                f"Successful: {len(successful_analyses)}\n"
                f"Failed: {len(symbols) - len(successful_analyses)}\n\n"
                f"Recommendations:\n{recommendations_str}",
                border_style="blue"
            ))

        return results

    def display_agent_info(self) -> None:
        """Display information about all agents in the crew"""
        console.print(Panel.fit(
            "[bold cyan]🤖 Financial Analysis Agent Crew[/bold cyan]",
            border_style="cyan"
        ))
        
        for agent in self.agents:
            agent.display_info()
            console.print()

    def get_workflow_status(self) -> Dict[str, str]:
        """Get the current status of the workflow"""
        return {
            "market_researcher": "Ready" if self.market_researcher else "Not ready",
            "data_analyst": "Ready" if self.data_analyst else "Not ready",
            "report_writer": "Ready" if self.report_writer else "Not ready",
            "llm_available": "Yes" if self.llm else "No"
        }