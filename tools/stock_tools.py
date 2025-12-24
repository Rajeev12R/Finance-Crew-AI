"""
Stock Data Tools - Fetches real-time and historical stock data
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import ta
from rich.console import Console
from rich.table import Table

console = Console()


@dataclass
class StockData:
    """Container for stock data"""
    symbol: str
    current_price: float
    price_change: float
    price_change_pct: float
    volume: int
    market_cap: float
    pe_ratio: Optional[float]
    dividend_yield: Optional[float]
    fifty_two_week_high: float
    fifty_two_week_low: float
    historical_data: pd.DataFrame


# Add this helper function to the StockDataTool class in stock_tools.py

class StockDataTool:
    """
    Tool for fetching and analyzing stock data using yfinance
    """

    def __init__(self):
        self.cache = {}
        self.exchange_suffixes = {
            'NSE': '.NS',  # National Stock Exchange of India
            'BSE': '.BO',  # Bombay Stock Exchange
            'NYSE': '',  # New York Stock Exchange (no suffix needed)
            'NASDAQ': '',  # NASDAQ (no suffix needed)
            'LSE': '.L',  # London Stock Exchange
            'TSE': '.T',  # Tokyo Stock Exchange
        }

    def normalize_symbol(self, symbol: str) -> str:
        """
        Normalize stock symbol for yfinance
        """
        symbol = symbol.upper().strip()

        # Common Indian stocks without suffixes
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
        }

        # Check if it's a known Indian stock
        if symbol in indian_stocks:
            return indian_stocks[symbol]

        # If already has a suffix, return as is
        if '.' in symbol:
            return symbol

        # Default to .NS for Indian stocks (assuming Indian context)
        # You can change this default based on your needs
        return f"{symbol}.NS"

    def get_stock_info(self, symbol: str) -> Dict[str, Any]:
        """
        Get comprehensive stock information

        Args:
            symbol: Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'RELIANCE.NS')

        Returns:
            Dictionary containing stock information
        """
        try:
            # Normalize the symbol
            normalized_symbol = self.normalize_symbol(symbol)
            console.print(f"[cyan]📊 Fetching data for {normalized_symbol}...[/cyan]")

            ticker = yf.Ticker(normalized_symbol)
            info = ticker.info

            # Check if we got valid data
            if not info or 'currentPrice' not in info:
                # Try alternative symbol
                if not symbol.endswith('.NS'):
                    alt_symbol = f"{symbol}.NS"
                    console.print(f"[yellow]⚠️ Trying alternative symbol: {alt_symbol}[/yellow]")
                    ticker = yf.Ticker(alt_symbol)
                    info = ticker.info
                    normalized_symbol = alt_symbol

            stock_info = {
                "symbol": normalized_symbol,
                "original_symbol": symbol,
                "name": info.get("longName", "N/A"),
                "sector": info.get("sector", "N/A"),
                "industry": info.get("industry", "N/A"),
                "current_price": info.get("currentPrice", info.get("regularMarketPrice", 0)),
                "previous_close": info.get("previousClose", 0),
                "open": info.get("open", 0),
                "day_high": info.get("dayHigh", 0),
                "day_low": info.get("dayLow", 0),
                "volume": info.get("volume", 0),
                "avg_volume": info.get("averageVolume", 0),
                "market_cap": info.get("marketCap", 0),
                "pe_ratio": info.get("trailingPE", None),
                "forward_pe": info.get("forwardPE", None),
                "peg_ratio": info.get("pegRatio", None),
                "price_to_book": info.get("priceToBook", None),
                "dividend_yield": info.get("dividendYield", None),
                "beta": info.get("beta", None),
                "fifty_two_week_high": info.get("fiftyTwoWeekHigh", 0),
                "fifty_two_week_low": info.get("fiftyTwoWeekLow", 0),
                "fifty_day_avg": info.get("fiftyDayAverage", 0),
                "two_hundred_day_avg": info.get("twoHundredDayAverage", 0),
                "eps": info.get("trailingEps", None),
                "revenue": info.get("totalRevenue", 0),
                "profit_margin": info.get("profitMargins", None),
                "currency": info.get("currency", "USD"),
                "exchange": info.get("exchange", "N/A"),
            }

            # Calculate price change
            if stock_info["current_price"] and stock_info["previous_close"]:
                change = stock_info["current_price"] - stock_info["previous_close"]
                change_pct = (change / stock_info["previous_close"]) * 100
                stock_info["price_change"] = round(change, 2)
                stock_info["price_change_pct"] = round(change_pct, 2)
            else:
                stock_info["price_change"] = 0
                stock_info["price_change_pct"] = 0

            console.print(f"[green]✅ Data fetched for {normalized_symbol}[/green]")
            return stock_info

        except Exception as e:
            console.print(f"[red]❌ Error fetching {symbol}: {e}[/red]")
            return {"error": str(e), "symbol": symbol}