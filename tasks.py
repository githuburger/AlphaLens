"""任务编排"""
from crewai import Task
from agents import rag_agent, parser_agent, coder_agent, executor_agent
from schemas import StockQuery

def create_tasks(query: str):
    """创建任务链"""

    # 任务1: RAG 检索
    rag_task = Task(
        description=f"检索与'{query}'相关的金融知识",
        agent=rag_agent,
        expected_output="相关金融术语和分析方法"
    )

    # 任务2: 需求解析
    parse_task = Task(
        description=f"解析查询: {query}，提取股票代码、分析类型、时间范围",
        agent=parser_agent,
        expected_output="结构化查询参数(JSON格式)",
        context=[rag_task]
    )

    # 任务3: 代码生成
    code_task = Task(
        description=(
            "根据解析结果生成完整可执行的 Python 股票分析代码。\n"
            "要求：\n"
            "1. 使用 yf.Ticker(symbol).history(period=...) 获取数据，不要同时传 period 和 start/end\n"
            "2. pandas 布尔条件必须用括号包裹，例如：(df['A'] > df['B']) & (df['C'] > df['D'])\n"
            "3. 所有图表必须保存到 'figures/' 目录下，文件名格式为 '{股票代码}_{图表类型}.png'，不要调用 plt.show()\n"
            "4. 在代码开头加上：import os; os.makedirs('figures', exist_ok=True)\n"
            "5. 只输出代码块，不要解释说明"
        ),
        agent=coder_agent,
        expected_output="完整可执行的 Python 代码块（```python ... ```）",
        context=[parse_task, rag_task]
    )

    # 任务4: 代码执行
    exec_task = Task(
        description="执行代码并生成分析报告",
        agent=executor_agent,
        expected_output="执行结果和图表路径",
        context=[code_task]
    )

    return [rag_task, parse_task, code_task, exec_task]
