"""FastMCP 工具服务"""
from mcp.server.fastmcp import FastMCP
import yfinance as yf
import pandas as pd

mcp = FastMCP("stock-analysis")

@mcp.tool()
def get_stock_price(symbol: str, period: str = "1mo") -> dict:
    """获取股票价格数据"""
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period=period)
    return {
        "symbol": symbol,
        "latest_price": float(hist['Close'].iloc[-1]),
        "change_pct": float((hist['Close'].iloc[-1] - hist['Close'].iloc[0]) / hist['Close'].iloc[0] * 100),
        "data": hist['Close'].tail(5).to_dict()
    }

@mcp.tool()
def get_stock_info(symbol: str) -> dict:
    """获取股票基本信息"""
    ticker = yf.Ticker(symbol)
    info = ticker.info
    return {
        "name": info.get("longName", symbol),
        "sector": info.get("sector", "N/A"),
        "pe_ratio": info.get("trailingPE", "N/A"),
        "market_cap": info.get("marketCap", "N/A"),
        "52w_high": info.get("fiftyTwoWeekHigh", "N/A"),
        "52w_low": info.get("fiftyTwoWeekLow", "N/A")
    }

@mcp.tool()
def calculate_indicators(symbol: str, period: str = "3mo") -> dict:
    """计算技术指标"""
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period=period)
    close = hist['Close']
    return {
        "ma20": float(close.rolling(20).mean().iloc[-1]),
        "ma60": float(close.rolling(60).mean().iloc[-1]) if len(close) >= 60 else None,
        "rsi": float(_calc_rsi(close)),
        "volatility": float(close.pct_change().std() * 100)
    }

def _calc_rsi(prices: pd.Series, period: int = 14) -> float:
    delta = prices.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss
    return float(100 - (100 / (1 + rs.iloc[-1])))

if __name__ == "__main__":
    mcp.run()
