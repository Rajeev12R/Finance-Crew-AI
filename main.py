#!/usr/bin/env python3
"""
Main entry point for Financial Analysis Agent Crew
"""

import sys
import argparse
import os
from datetime import datetime
from typing import List
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from models.llm_provider import LLMProvider
from crew.financial_crew import FinancialAnalysisCrew

console = Console()


def display_banner():
    """Display application banner"""
    banner = """
╔══════════════════════════════════════════════════════════════════╗
║                 📊 FINANCIAL ANALYSIS AGENT CREW                  ║
║          AI-Powered Multi-Agent Stock Analysis System            ║
╚══════════════════════════════════════════════════════════════════╝
    """
    console.print(banner, style="bold cyan")


def setup_argparse() -> argparse.ArgumentParser:
    """Set up command line argument parsing"""
    parser = argparse.ArgumentParser(
        description="Financial Analysis Agent Crew - AI-powered stock analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s AAPL                         # Analyze Apple stock
  %(prog)s AAPL GOOGL MSFT             # Analyze multiple stocks
  %(prog)s AAPL --period 6mo           # Analyze last 6 months
  %(prog)s --list-models               # List available LLM models
  %(prog)s --test                      # Run test analysis
        """
    )

    # Stock arguments
    parser.add_argument(
        "symbols",
        nargs="*",
        help="Stock symbol(s) to analyze (e.g., AAPL, GOOGL, MSFT)"
    )

    # Analysis options
    parser.add_argument(
        "--period",
        type=str,
        default="1y",
        choices=["1mo", "3mo", "6mo", "1y", "2y", "5y"],
        help="Analysis period (default: 1y)"
    )

    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Disable chart generation"
    )

    parser.add_argument(
        "--format",
        type=str,
        default="markdown",
        choices=["markdown", "html", "both"],
        help="Report format (default: markdown)"
    )

    # LLM options
    parser.add_argument(
        "--model",
        type=str,
        default="zephyr",
        help="HuggingFace model to use (default: zephyr)"
    )

    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Run without LLM (faster but less insightful)"
    )

    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available LLM models"
    )

    # Other options
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run a test analysis on sample stocks"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress all output except results"
    )

    return parser


def list_available_models():
    """Display available LLM models"""
    console.print(Panel.fit(
        "[bold cyan]🤖 Available LLM Models[/bold cyan]",
        border_style="cyan"
    ))
    LLMProvider.list_models()

    # Check if token is set
    token = os.getenv("HUGGINGFACE_API_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if token:
        console.print(f"\n[green]✅ HuggingFace token found: {token[:10]}...[/green]")
    else:
        console.print("\n[yellow]⚠️ No HuggingFace token found in environment variables[/yellow]")
        console.print("[cyan]Make sure your .env file contains: HUGGINGFACE_API_TOKEN=your_token_here[/cyan]")


def run_test_analysis():
    """Run a test analysis on sample stocks"""
    console.print(Panel.fit(
        "[bold yellow]🧪 Running Test Analysis[/bold yellow]",
        border_style="yellow"
    ))

    test_symbols = ["AAPL", "GOOGL"]
    console.print(f"Testing with symbols: {', '.join(test_symbols)}")

    try:
        # Initialize without LLM for faster testing
        crew = FinancialAnalysisCrew(
            llm_provider=None,
            verbose=True
        )

        results = crew.analyze_multiple_stocks(
            symbols=test_symbols,
            period="1mo",  # Short period for testing
            parallel=False
        )

        return results

    except Exception as e:
        console.print(f"[red]❌ Test failed: {e}[/red]")
        return None


def analyze_single_stock(symbol: str, args, llm_provider=None):
    """Analyze a single stock"""
    normalized_symbol = normalize_stock_symbol(symbol)

    if normalized_symbol != symbol:
        console.print(f"[yellow]⚠️ Normalized {symbol} to {normalized_symbol}[/yellow]")

    console.print(Panel.fit(
        f"[bold cyan]📈 Analyzing {normalized_symbol}[/bold cyan]",
        border_style="cyan"
    ))

    try:
        # Initialize crew
        crew = FinancialAnalysisCrew(
            llm_provider=llm_provider,
            verbose=args.verbose
        )

        # Run analysis
        results = crew.run(
            symbol=normalized_symbol,  # Use normalized symbol
            period=args.period,
            research_type="both",
            generate_charts=not args.no_charts,
            report_format=args.format
        )

        # Display final results summary
        if "error" not in results:
            display_results_summary(results)
        else:
            console.print(f"[red]❌ Analysis failed: {results['error']}[/red]")

        return results

    except Exception as e:
        console.print(f"[red]❌ Error analyzing {symbol}: {e}[/red]")
        return {"error": str(e), "symbol": symbol}


def normalize_stock_symbol(symbol: str) -> str:
    """
    Normalize stock symbol for yfinance

    Args:
        symbol: Stock symbol (e.g., 'AAPL', 'RELIANCE.NS', 'TCS')

    Returns:
        Normalized symbol with appropriate suffix
    """
    symbol = symbol.upper().strip()

    # If already has exchange suffix, return as is
    if '.' in symbol:
        return symbol

    # Common Indian stocks (add more as needed)
    indian_stocks = {
        'RELIANCE': 'RELIANCE.NS',
        'TCS': 'TCS.NS',
        'INFY': 'INFY.NS',
        'HDFCBANK': 'HDFCBANK.NS',
        'ICICIBANK': 'ICICIBANK.NS',
        'SBIN': 'SBIN.NS',
        'WIPRO': 'WIPRO.NS',
        'HINDUNILVR': 'HINDUNILVR.NS',
        'ITC': 'ITC.NS',
        'BHARTIARTL': 'BHARTIARTL.NS',
        'AXISBANK': 'AXISBANK.NS',
        'KOTAKBANK': 'KOTAKBANK.NS',
        'LT': 'LT.NS',
        'MARUTI': 'MARUTI.NS',
        'SUNPHARMA': 'SUNPHARMA.NS',
        'ONGC': 'ONGC.NS',
        'NTPC': 'NTPC.NS',
        'POWERGRID': 'POWERGRID.NS',
        'TATAMOTORS': 'TATAMOTORS.NS',
        'TATASTEEL': 'TATASTEEL.NS',
    }

    # Check if it's a known Indian stock
    if symbol in indian_stocks:
        return indian_stocks[symbol]

    # For unknown symbols, default to .NS (Indian) or no suffix (US)
    # You might want to make this configurable
    return symbol  # Try without suffix first


def analyze_multiple_stocks(symbols: List[str], args, llm_provider=None):
    """Analyze multiple stocks"""
    console.print(Panel.fit(
        f"[bold cyan]📊 Analyzing {len(symbols)} stocks[/bold cyan]",
        border_style="cyan"
    ))

    # Initialize crew
    crew = FinancialAnalysisCrew(
        llm_provider=llm_provider,
        verbose=args.verbose
    )

    # Run analysis for all stocks
    results = {}
    for symbol in symbols:
        result = analyze_single_stock(symbol, args, llm_provider)
        results[symbol] = result
        console.print()  # Add spacing between stocks

    # Display comparison table
    display_comparison_table(results)

    return results


def display_results_summary(results: dict):
    """Display a summary of analysis results"""
    if "error" in results:
        return

    symbol = results.get("symbol", "Unknown")
    workflow = results.get("workflow", {})

    # Extract recommendations
    rec_data = workflow.get("report_writing", {}).get("result", {}).get("recommendations", {})

    table = Table(title=f"📋 Analysis Summary for {symbol}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Analysis Time", f"{results.get('total_time', 0):.2f} seconds")
    table.add_row("Recommendation", rec_data.get("action", "N/A"))
    table.add_row("Confidence", rec_data.get("confidence", "N/A"))
    table.add_row("Target Price", f"${rec_data.get('target_price', 0):.2f}")
    table.add_row("Risk Level", rec_data.get("risk_level", "N/A"))
    table.add_row("Reports Generated", str(len(results.get("final_files", []))))

    console.print(table)


def display_comparison_table(results: dict):
    """Display comparison table for multiple stocks"""
    successful_results = {k: v for k, v in results.items() if "error" not in v}

    if not successful_results:
        console.print("[yellow]⚠️ No successful analyses to compare[/yellow]")
        return

    table = Table(title="📊 Stock Comparison")
    table.add_column("Symbol", style="cyan")
    table.add_column("Recommendation", justify="center")
    table.add_column("Confidence", justify="center")
    table.add_column("Target Price", justify="right")
    table.add_column("Risk", justify="center")
    table.add_column("Analysis Time", justify="right")

    for symbol, result in successful_results.items():
        workflow = result.get("workflow", {})
        rec_data = workflow.get("report_writing", {}).get("result", {}).get("recommendations", {})

        # Color code recommendation
        action = rec_data.get("action", "HOLD")
        if action == "BUY":
            action_display = f"[green]{action}[/green]"
        elif action == "SELL":
            action_display = f"[red]{action}[/red]"
        else:
            action_display = f"[yellow]{action}[/yellow]"

        table.add_row(
            symbol,
            action_display,
            rec_data.get("confidence", "N/A"),
            f"${rec_data.get('target_price', 0):.2f}",
            rec_data.get("risk_level", "N/A"),
            f"{result.get('total_time', 0):.1f}s"
        )

    console.print(table)


def main():
    """Main entry point"""
    display_banner()

    # Check if .env file exists
    if not os.path.exists(".env"):
        console.print("[yellow]⚠️ No .env file found. Creating one with instructions...[/yellow]")
        with open(".env", "w") as f:
            f.write("# HuggingFace API Token\n")
            f.write("# Get your free token at: https://huggingface.co/settings/tokens\n")
            f.write("HUGGINGFACE_API_TOKEN=your_token_here\n\n")
            f.write("# Optional: HuggingFace Hub token (for compatibility)\n")
            f.write("HUGGINGFACEHUB_API_TOKEN=your_token_here\n")
        console.print("[green]✅ Created .env file. Please edit it with your actual token.[/green]")

    parser = setup_argparse()
    args = parser.parse_args()

    # Handle special commands
    if args.list_models:
        list_available_models()
        return

    if args.test:
        run_test_analysis()
        return

    # Check if symbols are provided
    if not args.symbols:
        console.print("[yellow]⚠️ No stock symbols provided![/yellow]")
        console.print("\n[cyan]Usage examples:[/cyan]")
        console.print("  python main.py AAPL")
        console.print("  python main.py AAPL GOOGL MSFT")
        console.print("  python main.py --test (for testing)")
        console.print("\nUse --help for more options")
        return

    # Check for HuggingFace token
    token = os.getenv("HUGGINGFACE_API_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")

    # Set up LLM provider
    llm_provider = None
    if not args.no_llm:
        if not token or token == "your_token_here":
            console.print("[yellow]⚠️ No valid HuggingFace token found![/yellow]")
            console.print("[cyan]Please add your token to the .env file:[/cyan]")
            console.print("HUGGINGFACE_API_TOKEN=your_actual_token_here")
            console.print("[yellow]⚠️ Running without LLM (analysis will be less insightful)[/yellow]")
        else:
            try:
                console.print(f"[green]✅ Using HuggingFace token: {token[:10]}...[/green]")
                llm_provider = LLMProvider(
                    model_name=args.model,
                    huggingface_token=token,
                    temperature=0.7,
                    max_tokens=2048
                )
                console.print(f"[green]🤖 Using model: {args.model}[/green]")
            except Exception as e:
                console.print(f"[yellow]⚠️ Could not initialize LLM: {e}[/yellow]")
                console.print("[yellow]⚠️ Running without LLM (analysis will be less insightful)[/yellow]")
    else:
        console.print("[yellow]⚠️ Running without LLM (analysis will be less insightful)[/yellow]")

    # Run analysis
    start_time = datetime.now()

    if len(args.symbols) == 1:
        results = analyze_single_stock(args.symbols[0], args, llm_provider)
    else:
        results = analyze_multiple_stocks(args.symbols, args, llm_provider)

    # Display final summary
    end_time = datetime.now()
    total_time = (end_time - start_time).total_seconds()

    console.print(Panel.fit(
        f"""[bold green]🎉 Analysis Complete![/bold green]

Total Time: {total_time:.2f} seconds
Stocks Analyzed: {len(args.symbols)}
Reports Generated: charts/ and reports/ directories

Next Steps:
• Check the 'reports/' directory for detailed analysis reports
• Check the 'charts/' directory for visualizations
• Review recommendations above""",
        border_style="green"
    ))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[yellow]⚠️ Analysis interrupted by user[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]❌ Unexpected error: {e}[/red]")
        import traceback

        console.print(traceback.format_exc())
        sys.exit(1)