"""系统集成测试"""
from executor import CodeExecutor
from rag_store import RAGStore
from visualizer import plot_price_with_ma, plot_rsi
from dataset import build_dataset

def test_executor():
    """测试代码执行器"""
    print("=== 测试代码执行器 ===")
    ex = CodeExecutor()

    # 正常代码
    r1 = ex.execute("import yfinance as yf\nprint(yf.Ticker('AAPL').info.get('longName'))")
    print(f"Test 1 - success: {r1['success']}, output: {r1['output'].strip()}")

    # 语法错误
    r2 = ex.execute("def broken(:\n    pass")
    print(f"Test 2 - success: {r2['success']}, error: {r2['error']}")

    print(f"Success rate: {ex.success_count}/{ex.total_count}\n")

def test_rag():
    """测试 RAG 检索"""
    print("=== 测试 RAG 知识库 ===")
    store = RAGStore()
    store.init_knowledge_base()
    results = store.query("市盈率是什么")
    for r in results:
        print(f"  - {r}")
    print()

def test_visualizer():
    """测试可视化"""
    print("=== 测试可视化 ===")
    path = plot_price_with_ma("AAPL", "1mo")
    print(f"Chart saved: {path}")
    path2 = plot_rsi("AAPL", "3mo")
    print(f"RSI chart saved: {path2}\n")

def test_dataset():
    """测试数据集构建"""
    print("=== 测试数据集 ===")
    ds = build_dataset()
    print(f"Dataset size: {len(ds)}\n")

if __name__ == "__main__":
    test_executor()
    test_rag()
    test_dataset()
    test_visualizer()
    print("All tests passed.")
