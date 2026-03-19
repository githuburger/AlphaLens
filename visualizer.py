"""股票可视化工具"""
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
from config import CACHE_DIR

def plot_price_with_ma(symbol: str, period: str = "3mo", save: bool = True) -> str:
    """绘制价格 + 均线图"""
    data = yf.download(symbol, period=period, progress=False)
    close = data['Close'].squeeze()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={'height_ratios': [3, 1]})

    # 价格和均线
    ax1.plot(close, label='Close', linewidth=1.5, color='#2196F3')
    if len(close) >= 20:
        ax1.plot(close.rolling(20).mean(), label='MA20', linestyle='--', color='#FF9800', alpha=0.8)
    if len(close) >= 60:
        ax1.plot(close.rolling(60).mean(), label='MA60', linestyle='--', color='#F44336', alpha=0.8)

    ax1.set_title(f'{symbol} Price Analysis ({period})', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Price (USD)')
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 成交量
    volume = data['Volume'].squeeze()
    colors = ['#4CAF50' if c >= o else '#F44336'
              for c, o in zip(data['Close'].squeeze(), data['Open'].squeeze())]
    ax2.bar(data.index, volume, color=colors, alpha=0.7)
    ax2.set_ylabel('Volume')
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = f"{CACHE_DIR}/{symbol}_{period}.png"
    if save:
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        return path
    plt.show()
    return ""

def plot_rsi(symbol: str, period: str = "3mo") -> str:
    """绘制 RSI 指标"""
    data = yf.download(symbol, period=period, progress=False)
    close = data['Close'].squeeze()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / loss)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    ax1.plot(close, color='#2196F3')
    ax1.set_title(f'{symbol} RSI Analysis')
    ax1.set_ylabel('Price')
    ax1.grid(alpha=0.3)

    ax2.plot(rsi, color='#9C27B0')
    ax2.axhline(70, color='#F44336', linestyle='--', alpha=0.7, label='Overbought (70)')
    ax2.axhline(30, color='#4CAF50', linestyle='--', alpha=0.7, label='Oversold (30)')
    ax2.fill_between(rsi.index, rsi, 70, where=(rsi >= 70), alpha=0.2, color='#F44336')
    ax2.fill_between(rsi.index, rsi, 30, where=(rsi <= 30), alpha=0.2, color='#4CAF50')
    ax2.set_ylabel('RSI')
    ax2.set_ylim(0, 100)
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = f"{CACHE_DIR}/{symbol}_rsi.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path

if __name__ == "__main__":
    print(plot_price_with_ma("AAPL", "3mo"))
    print(plot_rsi("AAPL", "3mo"))
