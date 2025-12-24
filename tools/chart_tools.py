"""
Chart Generation Tools - Creates professional financial charts
"""
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import os
from rich.console import Console

console = Console()

# Set style for professional looking charts
plt.style.use('seaborn-v0_8-darkgrid')


class ChartTools:
    """
    Tools for generating professional financial charts
    """

    def __init__(self, output_dir: str = "charts"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Color scheme
        self.colors = {
            "primary": "#2196F3",
            "secondary": "#FF9800",
            "positive": "#4CAF50",
            "negative": "#F44336",
            "neutral": "#9E9E9E",
            "background": "#FAFAFA",
        }

    def create_price_chart(
            self,
            df: pd.DataFrame,
            symbol: str,
            show_volume: bool = True,
            show_ma: bool = True,
            save: bool = True
    ) -> str:
        """
        Create a comprehensive price chart with volume
        """
        if df.empty:
            console.print("[red]❌ No data for chart[/red]")
            return ""

        # Create figure with subplots
        if show_volume:
            fig, (ax1, ax2) = plt.subplots(
                2, 1, figsize=(14, 10),
                gridspec_kw={'height_ratios': [3, 1]},
                sharex=True
            )
        else:
            fig, ax1 = plt.subplots(1, 1, figsize=(14, 8))

        # Ensure we have datetime index
        if 'date' in df.columns:
            df = df.set_index('date')

        # Price plot
        ax1.plot(
            df.index, df['close'],
            color=self.colors['primary'],
            linewidth=2,
            label='Close Price'
        )

        # Add moving averages
        if show_ma and len(df) > 50:
            df['sma_20'] = df['close'].rolling(window=20).mean()
            df['sma_50'] = df['close'].rolling(window=50).mean()

            ax1.plot(
                df.index, df['sma_20'],
                color=self.colors['secondary'],
                linewidth=1.5,
                linestyle='--',
                label='SMA 20'
            )
            ax1.plot(
                df.index, df['sma_50'],
                color=self.colors['positive'],
                linewidth=1.5,
                linestyle='--',
                label='SMA 50'
            )

        # Fill between high and low
        ax1.fill_between(
            df.index, df['low'], df['high'],
            alpha=0.3,
            color=self.colors['primary'],
            label='Daily Range'
        )

        ax1.set_title(f'{symbol} Stock Price', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Price ($)', fontsize=12)
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)

        # Volume plot
        if show_volume:
            colors = [
                self.colors['positive'] if df['close'].iloc[i] >= df['open'].iloc[i]
                else self.colors['negative']
                for i in range(len(df))
            ]
            ax2.bar(df.index, df['volume'], color=colors, alpha=0.7)
            ax2.set_ylabel('Volume', fontsize=12)
            ax2.set_xlabel('Date', fontsize=12)

            # Format volume axis
            ax2.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda x, p: f'{x / 1e6:.1f}M' if x >= 1e6 else f'{x / 1e3:.0f}K')
            )

        # Format x-axis
        plt.gcf().autofmt_xdate()

        plt.tight_layout()

        # Save chart
        if save:
            filepath = os.path.join(self.output_dir, f"{symbol}_price_chart.png")
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            console.print(f"[green]📊 Chart saved: {filepath}[/green]")
            plt.close()
            return filepath

        plt.show()
        return ""

    def create_candlestick_chart(
            self,
            df: pd.DataFrame,
            symbol: str,
            last_n_days: int = 60,
            save: bool = True
    ) -> str:
        """
        Create a candlestick chart
        """
        if df.empty:
            return ""

        # Take last n days
        df = df.tail(last_n_days).copy()

        fig, ax = plt.subplots(figsize=(14, 8))

        # Create candlesticks
        for i in range(len(df)):
            row = df.iloc[i]
            color = self.colors['positive'] if row['close'] >= row['open'] else self.colors['negative']

            # Draw the wick
            ax.plot(
                [i, i],
                [row['low'], row['high']],
                color=color,
                linewidth=1
            )

            # Draw the body
            body_bottom = min(row['open'], row['close'])
            body_height = abs(row['close'] - row['open'])

            rect = plt.Rectangle(
                (i - 0.3, body_bottom),
                0.6, body_height,
                facecolor=color,
                edgecolor=color
            )
            ax.add_patch(rect)

        ax.set_title(f'{symbol} Candlestick Chart (Last {last_n_days} Days)', fontsize=16, fontweight='bold')
        ax.set_ylabel('Price ($)', fontsize=12)
        ax.set_xlabel('Days', fontsize=12)
        ax.grid(True, alpha=0.3)

        # Set x-axis labels
        step = max(1, len(df) // 10)
        ax.set_xticks(range(0, len(df), step))
        ax.set_xticklabels(
            [df.index[i].strftime('%Y-%m-%d') if hasattr(df.index[i], 'strftime') else str(df.index[i]) for i in
             range(0, len(df), step)], rotation=45)

        plt.tight_layout()

        if save:
            filepath = os.path.join(self.output_dir, f"{symbol}_candlestick.png")
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            console.print(f"[green]📊 Candlestick chart saved: {filepath}[/green]")
            plt.close()
            return filepath

        plt.show()
        return ""

    def create_technical_chart(
            self,
            df: pd.DataFrame,
            symbol: str,
            indicators: Dict,
            save: bool = True
    ) -> str:
        """
        Create a chart with technical indicators
        """
        if df.empty:
            return ""

        import ta

        # Calculate indicators
        df = df.copy()
        df['rsi'] = ta.momentum.rsi(df['close'], window=14)

        macd = ta.trend.MACD(df['close'])
        df['macd'] = macd.macd()
        df['macd_signal'] = macd.macd_signal()
        df['macd_hist'] = macd.macd_diff()

        bb = ta.volatility.BollingerBands(df['close'])
        df['bb_upper'] = bb.bollinger_hband()
        df['bb_lower'] = bb.bollinger_lband()
        df['bb_middle'] = bb.bollinger_mavg()

        # Create figure with subplots
        fig, axes = plt.subplots(4, 1, figsize=(14, 16), gridspec_kw={'height_ratios': [3, 1, 1, 1]})

        # Price with Bollinger Bands
        axes[0].plot(df.index, df['close'], label='Close', color=self.colors['primary'], linewidth=2)
        axes[0].plot(df.index, df['bb_upper'], label='BB Upper', color=self.colors['negative'], linestyle='--',
                     alpha=0.7)
        axes[0].plot(df.index, df['bb_lower'], label='BB Lower', color=self.colors['positive'], linestyle='--',
                     alpha=0.7)
        axes[0].fill_between(df.index, df['bb_lower'], df['bb_upper'], alpha=0.1, color=self.colors['primary'])
        axes[0].set_title(f'{symbol} Technical Analysis', fontsize=16, fontweight='bold')
        axes[0].set_ylabel('Price ($)')
        axes[0].legend(loc='upper left')
        axes[0].grid(True, alpha=0.3)

        # Volume
        colors = [self.colors['positive'] if df['close'].iloc[i] >= df['open'].iloc[i] else self.colors['negative'] for
                  i in range(len(df))]
        axes[1].bar(df.index, df['volume'], color=colors, alpha=0.7)
        axes[1].set_ylabel('Volume')
        axes[1].grid(True, alpha=0.3)

        # RSI
        axes[2].plot(df.index, df['rsi'], color=self.colors['secondary'], linewidth=1.5)
        axes[2].axhline(y=70, color=self.colors['negative'], linestyle='--', alpha=0.7)
        axes[2].axhline(y=30, color=self.colors['positive'], linestyle='--', alpha=0.7)
        axes[2].fill_between(df.index, 30, 70, alpha=0.1, color=self.colors['neutral'])
        axes[2].set_ylabel('RSI')
        axes[2].set_ylim(0, 100)
        axes[2].grid(True, alpha=0.3)

        # MACD
        axes[3].plot(df.index, df['macd'], label='MACD', color=self.colors['primary'], linewidth=1.5)
        axes[3].plot(df.index, df['macd_signal'], label='Signal', color=self.colors['secondary'], linewidth=1.5)
        colors = [self.colors['positive'] if v >= 0 else self.colors['negative'] for v in df['macd_hist']]
        axes[3].bar(df.index, df['macd_hist'], color=colors, alpha=0.5)
        axes[3].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        axes[3].set_ylabel('MACD')
        axes[3].set_xlabel('Date')
        axes[3].legend(loc='upper left')
        axes[3].grid(True, alpha=0.3)

        plt.tight_layout()

        if save:
            filepath = os.path.join(self.output_dir, f"{symbol}_technical.png")
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            console.print(f"[green]📊 Technical chart saved: {filepath}[/green]")
            plt.close()
            return filepath

        plt.show()
        return ""

    def create_comparison_chart(
            self,
            stocks_data: Dict[str, pd.DataFrame],
            normalize: bool = True,
            save: bool = True
    ) -> str:
        """
        Create a comparison chart for multiple stocks
        """
        fig, ax = plt.subplots(figsize=(14, 8))

        for symbol, df in stocks_data.items():
            if df.empty:
                continue

            if normalize:
                # Normalize to percentage change from start
                normalized = (df['close'] / df['close'].iloc[0] - 1) * 100
                ax.plot(df.index, normalized, label=symbol, linewidth=2)
            else:
                ax.plot(df.index, df['close'], label=symbol, linewidth=2)

        title = 'Stock Performance Comparison'
        if normalize:
            title += ' (% Change)'
            ax.set_ylabel('Change (%)')
        else:
            ax.set_ylabel('Price ($)')

        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Date')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)

        plt.gcf().autofmt_xdate()
        plt.tight_layout()

        if save:
            symbols_str = '_'.join(stocks_data.keys())
            filepath = os.path.join(self.output_dir, f"comparison_{symbols_str}.png")
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            console.print(f"[green]📊 Comparison chart saved: {filepath}[/green]")
            plt.close()
            return filepath

        plt.show()
        return ""