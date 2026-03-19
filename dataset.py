"""金融场景数据集构建"""
import json
from datasets import Dataset

FINANCIAL_DATASET = [
    # 价格查询
    {"prompt": "查询AAPL今日股价", "code": "import yfinance as yf\nt = yf.Ticker('AAPL')\nprint(t.history(period='1d')['Close'].iloc[-1])"},
    {"prompt": "获取TSLA最近5天收盘价", "code": "import yfinance as yf\ndata = yf.download('TSLA', period='5d')\nprint(data['Close'])"},
    {"prompt": "查看MSFT本周涨跌幅", "code": "import yfinance as yf\nd = yf.download('MSFT', period='5d')['Close']\nprint(f'{(d.iloc[-1]-d.iloc[0])/d.iloc[0]*100:.2f}%')"},

    # 技术指标
    {"prompt": "计算AAPL 20日均线", "code": "import yfinance as yf\nd = yf.download('AAPL', period='3mo')['Close']\nprint(d.rolling(20).mean().iloc[-1])"},
    {"prompt": "计算NVDA的RSI指标", "code": "import yfinance as yf\nimport pandas as pd\nd = yf.download('NVDA', period='3mo')['Close']\ndelta = d.diff()\ngain = delta.clip(lower=0).rolling(14).mean()\nloss = (-delta.clip(upper=0)).rolling(14).mean()\nrsi = 100 - 100/(1+gain/loss)\nprint(f'RSI: {rsi.iloc[-1]:.2f}')"},
    {"prompt": "计算TSLA的MACD", "code": "import yfinance as yf\nd = yf.download('TSLA', period='6mo')['Close']\nema12 = d.ewm(span=12).mean()\nema26 = d.ewm(span=26).mean()\nmacd = ema12 - ema26\nsignal = macd.ewm(span=9).mean()\nprint(f'MACD: {macd.iloc[-1]:.4f}, Signal: {signal.iloc[-1]:.4f}')"},

    # 可视化
    {"prompt": "绘制AAPL近3个月K线图", "code": "import yfinance as yf\nimport matplotlib.pyplot as plt\nd = yf.download('AAPL', period='3mo')\nfig, ax = plt.subplots(figsize=(12,6))\nax.plot(d.index, d['Close'], label='Close')\nax.set_title('AAPL 3-Month Price')\nax.legend()\nplt.savefig('aapl_chart.png')\nprint('Chart saved: aapl_chart.png')"},
    {"prompt": "绘制MSFT价格和成交量", "code": "import yfinance as yf\nimport matplotlib.pyplot as plt\nd = yf.download('MSFT', period='1mo')\nfig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12,8))\nax1.plot(d['Close'])\nax1.set_title('MSFT Close Price')\nax2.bar(d.index, d['Volume'])\nax2.set_title('Volume')\nplt.tight_layout()\nplt.savefig('msft_chart.png')\nprint('Saved: msft_chart.png')"},

    # 基本面
    {"prompt": "查询AAPL市盈率", "code": "import yfinance as yf\nt = yf.Ticker('AAPL')\npe = t.info.get('trailingPE', 'N/A')\nprint(f'AAPL PE Ratio: {pe}')"},
    {"prompt": "获取GOOGL公司基本信息", "code": "import yfinance as yf\nt = yf.Ticker('GOOGL')\ninfo = t.info\nprint(f\"Name: {info.get('longName')}\nSector: {info.get('sector')}\nMarket Cap: {info.get('marketCap'):,}\")"},

    # 对比分析
    {"prompt": "对比AAPL和MSFT近1个月涨跌", "code": "import yfinance as yf\nimport matplotlib.pyplot as plt\nsymbols = ['AAPL', 'MSFT']\nfig, ax = plt.subplots(figsize=(12,6))\nfor s in symbols:\n    d = yf.download(s, period='1mo')['Close']\n    norm = d / d.iloc[0] * 100\n    ax.plot(norm, label=s)\nax.legend()\nax.set_title('Normalized Price Comparison')\nplt.savefig('compare.png')\nprint('Saved: compare.png')"},
]

def build_dataset(output_path: str = "./data/financial_dataset.json"):
    """保存数据集"""
    import os
    os.makedirs("./data", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(FINANCIAL_DATASET, f, ensure_ascii=False, indent=2)
    print(f"Dataset saved: {len(FINANCIAL_DATASET)} samples -> {output_path}")
    return Dataset.from_list(FINANCIAL_DATASET)

if __name__ == "__main__":
    build_dataset()
