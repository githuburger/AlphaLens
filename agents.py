"""CrewAI 智能体定义"""
from crewai import Agent, Task, Crew, LLM
from config import OLLAMA_BASE_URL, MODEL_NAME
from rag_store import RAGStore

# 初始化 LLM
llm = LLM(model=f"ollama/{MODEL_NAME}", base_url=OLLAMA_BASE_URL, timeout=300)
rag_store = RAGStore()

# 1. RAG 检索智能体
rag_agent = Agent(
    role="金融知识检索专家",
    goal="从向量库检索相关金融知识",
    backstory="精通金融术语和市场规则，能快速定位关键信息",
    llm=llm,
    verbose=True
)

# 2. 需求解析智能体
parser_agent = Agent(
    role="需求分析师",
    goal="解析用户查询意图并提取关键参数",
    backstory="理解自然语言查询，转换为结构化任务",
    llm=llm,
    verbose=True
)

# 3. 代码生成智能体
coder_agent = Agent(
    role="Python 代码生成器",
    goal="生成股票数据获取和分析代码",
    backstory="精通 yfinance 和 matplotlib，生成高质量分析代码",
    llm=llm,
    verbose=True
)

# 4. 代码执行智能体
executor_agent = Agent(
    role="代码执行器",
    goal="安全执行代码并返回结果",
    backstory="在沙箱环境执行代码，捕获异常并生成可视化",
    llm=llm,
    verbose=True
)

# 5. 报告生成智能体
report_agent = Agent(
    role="金融分析师",
    goal="根据股票数据执行结果撰写专业分析报告",
    backstory="具备丰富的股票技术分析经验，能解读技术指标并给出投资建议",
    llm=llm,
    verbose=False
)
