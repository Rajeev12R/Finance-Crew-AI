"""
Technical and Fundamental Analysis Tools
"""
import pandas as pd
import numpy as np
import ta
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from rich.console import Console
from rich.table import Table

console = Console()


@dataclass
class TechnicalIndicators:
    """Container for technical indicators"""
    sma_20: float
    sma_50: float
    sma_200: float
    ema_12: float
    ema_26: float
    rsi: float
    macd: float
    macd_signal: float
    macd_histogram: float
    bollinger_upper: float
    bollinger_middle: float
    bollinger_lower: float
    atr: float
    volume_sma: float


class TechnicalAnalysisTool:
    """
    Comprehensive technical analysis tools
    """

    def calculate_all_indicators(
            self,
            df: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Calculate all technical indicators for a stock

        Args:
            df: DataFrame with OHLCV data

        Returns:
            Dictionary with all indicators
        """
        if df.empty:
            return {"error": "No data provided"}

        # Ensure column names are lowercase
        df.columns = [col.lower() for col in df.columns]

        indicators = {}

        try:
            # Moving Averages
            indicators["sma_20"] = ta.trend.sma_indicator(df["close"], window=20).iloc[-1]
            indicators["sma_50"] = ta.trend.sma_indicator(df["close"], window=50).iloc[-1]
            indicators["sma_200"] = ta.trend.sma_indicator(df["close"], window=200).iloc[-1]
            indicators["ema_12"] = ta.trend.ema_indicator(df["close"], window=12).iloc[-1]
            indicators["ema_26"] = ta.trend.ema_indicator(df["close"], window=26).iloc[-1]

            # RSI
            indicators["rsi"] = ta.momentum.rsi(df["close"], window=14).iloc[-1]

            # MACD
            macd = ta.trend.MACD(df["close"])
            indicators["macd"] = macd.macd().iloc[-1]
            indicators["macd_signal"] = macd.macd_signal().iloc[-1]
            indicators["macd_histogram"] = macd.macd_diff().iloc[-1]

            # Bollinger Bands
            bollinger = ta.volatility.BollingerBands(df["close"])
            indicators["bollinger_upper"] = bollinger.bollinger_hband().iloc[-1]
            indicators["bollinger_middle"] = bollinger.bollinger_mavg().iloc[-1]
            indicators["bollinger_lower"] = bollinger.bollinger_lband().iloc[-1]

            # ATR (Volatility)
            indicators["atr"] = ta.volatility.average_true_range(
                df["high"], df["low"], df["close"]
            ).iloc[-1]

            # Stochastic
            stoch = ta.momentum.StochasticOscillator(df["high"], df["low"], df["close"])
            indicators["stoch_k"] = stoch.stoch().iloc[-1]
            indicators["stoch_d"] = stoch.stoch_signal().iloc[-1]

            # Volume indicators
            indicators["volume_sma_20"] = df["volume"].rolling(window=20).mean().iloc[-1]
            indicators["volume_ratio"] = df["volume"].iloc[-1] / indicators["volume_sma_20"]

            # Current price
            indicators["current_price"] = df["close"].iloc[-1]

            # Price position relative to MAs
            indicators["above_sma_20"] = indicators["current_price"] > indicators["sma_20"]
            indicators["above_sma_50"] = indicators["current_price"] > indicators["sma_50"]
            indicators["above_sma_200"] = indicators["current_price"] > indicators["sma_200"]

        except Exception as e:
            console.print(f"[red]❌ Error calculating indicators: {e}[/red]")
            indicators["error"] = str(e)

        return indicators

    def get_trading_signals(
            self,
            indicators: Dict[str, Any]
    ) -> Dict[str, str]:
        """
        Generate trading signals based on indicators
        """
        signals = {}

        # RSI Signal
        rsi = indicators.get("rsi", 50)
        if rsi > 70:
            signals["rsi"] = "OVERBOUGHT - Consider Selling"
        elif rsi < 30:
            signals["rsi"] = "OVERSOLD - Consider Buying"
        else:
            signals["rsi"] = "NEUTRAL"

        # MACD Signal
        macd = indicators.get("macd", 0)
        macd_signal = indicators.get("macd_signal", 0)
        if macd > macd_signal:
            signals["macd"] = "BULLISH - MACD above signal line"
        else:
            signals["macd"] = "BEARISH - MACD below signal line"

        # Moving Average Signal
        if indicators.get("above_sma_20") and indicators.get("above_sma_50"):
            signals["ma_trend"] = "BULLISH - Price above key MAs"
        elif not indicators.get("above_sma_20") and not indicators.get("above_sma_50"):
            signals["ma_trend"] = "BEARISH - Price below key MAs"
        else:
            signals["ma_trend"] = "MIXED - Conflicting MA signals"

        # Bollinger Band Signal
        price = indicators.get("current_price", 0)
        bb_upper = indicators.get("bollinger_upper", float('inf'))
        bb_lower = indicators.get("bollinger_lower", 0)

        if price > bb_upper:
            signals["bollinger"] = "OVERBOUGHT - Price above upper band"
        elif price < bb_lower:
            signals["bollinger"] = "OVERSOLD - Price below lower band"
        else:
            signals["bollinger"] = "NEUTRAL - Price within bands"

        # Volume Signal
        vol_ratio = indicators.get("volume_ratio", 1)
        if vol_ratio > 1.5:
            signals["volume"] = "HIGH VOLUME - Strong momentum"
        elif vol_ratio < 0.5:
            signals["volume"] = "LOW VOLUME - Weak momentum"
        else:
            signals["volume"] = "NORMAL VOLUME"

        # Overall Signal
        bullish_count = sum(1 for s in signals.values() if "BULLISH" in s or "OVERSOLD" in s)
        bearish_count = sum(1 for s in signals.values() if "BEARISH" in s or "OVERBOUGHT" in s)

        if bullish_count > bearish_count:
            signals["overall"] = "BULLISH"
        elif bearish_count > bullish_count:
            signals["overall"] = "BEARISH"
        else:
            signals["overall"] = "NEUTRAL"

        return signals

    def calculate_returns(
            self,
            df: pd.DataFrame
    ) -> Dict[str, float]:
        """Calculate various return metrics"""
        if df.empty or len(df) < 2:
            return {}

        df = df.copy()
        df["daily_return"] = df["close"].pct_change()

        returns = {
            "daily_return": df["daily_return"].iloc[-1] * 100,
            "weekly_return": ((df["close"].iloc[-1] / df["close"].iloc[-5]) - 1) * 100 if len(df) >= 5 else None,
            "monthly_return": ((df["close"].iloc[-1] / df["close"].iloc[-22]) - 1) * 100 if len(df) >= 22 else None,
            "ytd_return": ((df["close"].iloc[-1] / df["close"].iloc[0]) - 1) * 100,
            "volatility": df["daily_return"].std() * np.sqrt(252) * 100,  # Annualized
            "sharpe_ratio": (df["daily_return"].mean() * 252) / (df["daily_return"].std() * np.sqrt(252)) if df[
                                                                                                                 "daily_return"].std() != 0 else 0,
            "max_drawdown": self._calculate_max_drawdown(df["close"]),
        }

        return {k: round(v, 2) if v is not None else None for k, v in returns.items()}

    def _calculate_max_drawdown(self, prices: pd.Series) -> float:
        """Calculate maximum drawdown"""
        cummax = prices.cummax()
        drawdown = (prices - cummax) / cummax
        return drawdown.min() * 100

    def support_resistance_levels(
            self,
            df: pd.DataFrame,
            window: int = 20
    ) -> Dict[str, List[float]]:
        """Identify support and resistance levels"""
        if df.empty or len(df) < window:
            return {"support": [], "resistance": []}

        highs = df["high"].values
        lows = df["low"].values

        resistance_levels = []
        support_levels = []

        for i in range(window, len(df) - window):
            # Check for resistance (local maximum)
            if highs[i] == max(highs[i - window:i + window + 1]):
                resistance_levels.append(round(highs[i], 2))

            # Check for support (local minimum)
            if lows[i] == min(lows[i - window:i + window + 1]):
                support_levels.append(round(lows[i], 2))

        # Get unique levels and sort
        resistance_levels = sorted(list(set(resistance_levels)), reverse=True)[:5]
        support_levels = sorted(list(set(support_levels)), reverse=True)[:5]

        return {
            "resistance": resistance_levels,
            "support": support_levels
        }

    def format_analysis_for_agent(
            self,
            indicators: Dict[str, Any],
            signals: Dict[str, str],
            returns: Dict[str, float]
    ) -> str:
        """Format analysis results for agent consumption"""
        output = "📊 TECHNICAL ANALYSIS REPORT\n"
        output += "=" * 50 + "\n\n"

        # Price & Moving Averages
        output += "📈 PRICE & MOVING AVERAGES:\n"
        output += f"   Current Price: ${indicators.get('current_price', 'N/A'):.2f}\n"
        output += f"   SMA 20: ${indicators.get('sma_20', 'N/A'):.2f}\n"
        output += f"   SMA 50: ${indicators.get('sma_50', 'N/A'):.2f}\n"
        output += f"   SMA 200: ${indicators.get('sma_200', 'N/A'):.2f}\n\n"

        # Momentum Indicators
        output += "🔄 MOMENTUM INDICATORS:\n"
        output += f"   RSI (14): {indicators.get('rsi', 'N/A'):.2f}\n"
        output += f"   MACD: {indicators.get('macd', 'N/A'):.4f}\n"
        output += f"   MACD Signal: {indicators.get('macd_signal', 'N/A'):.4f}\n"
        output += f"   Stochastic K: {indicators.get('stoch_k', 'N/A'):.2f}\n\n"

        # Volatility
        output += "📉 VOLATILITY:\n"
        output += f"   ATR: ${indicators.get('atr', 'N/A'):.2f}\n"
        output += f"   Bollinger Upper: ${indicators.get('bollinger_upper', 'N/A'):.2f}\n"
        output += f"   Bollinger Lower: ${indicators.get('bollinger_lower', 'N/A'):.2f}\n\n"

        # Returns
        output += "💰 RETURNS:\n"
        for metric, value in returns.items():
            if value is not None:
                output += f"   {metric.replace('_', ' ').title()}: {value:.2f}%\n"
        output += "\n"

        # Signals
        output += "🚦 TRADING SIGNALS:\n"
        for indicator, signal in signals.items():
            output += f"   {indicator.upper()}: {signal}\n"

        return output