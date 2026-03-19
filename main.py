"""主入口"""
import re
import glob
import os
from datetime import datetime
from crewai import Crew, Process, Task
from agents import rag_agent, parser_agent, coder_agent, report_agent
from tasks import create_tasks
from rag_store import RAGStore
from executor import CodeExecutor

FIGURES_DIR = 'F:/chain/figures'
REPORTS_DIR = 'F:/chain/reports'

def run(query: str):
    """运行股票分析"""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # 初始化知识库
    store = RAGStore()
    store.init_knowledge_base()

    # 只用前3个 agent（RAG、解析、生成代码）
    tasks = create_tasks(query)
    code_tasks = tasks[:3]

    crew = Crew(
        agents=[rag_agent, parser_agent, coder_agent],
        tasks=code_tasks,
        process=Process.sequential,
        verbose=True
    )

    result = crew.kickoff()

    # 提取代码块
    raw = str(result)
    match = re.search(r'```(?:python)?\n(.*?)```', raw, re.DOTALL)
    code = match.group(1).strip() if match else raw.strip()

    # 修复：同时传了 period 和 start/end 时，删掉 period 参数
    if re.search(r'start\s*=', code) and re.search(r'period\s*=', code):
        code = re.sub(r"period\s*=\s*['\"][^'\"]*['\"],?\s*", '', code)
        code = re.sub(r'\(\s*,', '(', code)

    # 修复 plt.show()
    code = code.replace('plt.show()', '# plt.show()')

    # 将图片保存路径重定向到 figures/ 目录
    code = re.sub(
        r"plt\.savefig\(['\"](?!figures/)([^'\"]+\.png)['\"]",
        lambda m: f"plt.savefig('figures/{os.path.basename(m.group(1))}'",
        code
    )
    # 确保代码开头有 figures 目录创建
    if 'os.makedirs' not in code and 'figures/' in code:
        code = "import os\nos.makedirs('figures', exist_ok=True)\n" + code

    # 执行代码
    print("\n=== 执行生成的代码 ===")
    executor = CodeExecutor()
    exec_result = executor.execute(code)

    if exec_result['success']:
        output_text = exec_result['output'] or "（无文本输出）"

        # 查找 figures/ 目录下新生成的图表
        png_files = sorted(glob.glob(f'{FIGURES_DIR}/*.png'))

        # 生成文字报告
        print("\n=== 生成分析报告 ===")
        chart_info = "\n".join(png_files) if png_files else "无图表文件"
        report_task = Task(
            description=(
                f"用户查询：{query}\n\n"
                f"代码执行输出：\n{output_text}\n\n"
                f"生成的图表：\n{chart_info}\n\n"
                "请根据以上数据撰写一份专业的股票分析报告，包括：\n"
                "1. 价格走势总结\n"
                "2. 技术指标解读（均线、RSI、MACD等）\n"
                "3. 风险提示\n"
                "4. 短期投资建议\n"
                "报告使用中文，500字左右。"
            ),
            agent=report_agent,
            expected_output="完整的中文股票分析报告"
        )
        report_crew = Crew(agents=[report_agent], tasks=[report_task], verbose=False)
        report_text = str(report_crew.kickoff())

        # 生成 Markdown 报告文件
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        md_path = f'{REPORTS_DIR}/report_{timestamp}.md'

        img_section = "\n\n".join(
            f"![{os.path.basename(f)}](../figures/{os.path.basename(f)})"
            for f in png_files
        )

        md_content = f"""# 股票分析报告

**查询**：{query}
**生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## 图表

{img_section if img_section else "（无图表）"}

---

## 分析报告

{report_text}

---

## 数据输出

```
{output_text}
```
"""
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(md_content)

        print("\n" + "="*60)
        print("=== 股票分析报告 ===")
        print("="*60)
        print(report_text)
        print(f"\n=== 文件已保存 ===")
        print(f" MD报告: {md_path}")
        print(f" 图表目录: {FIGURES_DIR}/")
        for f in png_files:
            print(f"   - {os.path.basename(f)}")
    else:
        print(f"\n=== 执行失败 ===")
        print(f"错误: {exec_result['error']}")
        print(f"输出: {exec_result['output']}")

    return exec_result

if __name__ == "__main__":
    query = input("请输入股票分析需求 (例: 分析AAPL近3个月走势): ").strip()
    if not query:
        query = "分析AAPL近1个月价格走势并绘制图表"
    run(query)
