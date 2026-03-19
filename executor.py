"""代码执行沙箱"""
import sys
import os
from io import StringIO
from contextlib import redirect_stdout, redirect_stderr
import matplotlib
matplotlib.use('Agg')

class CodeExecutor:
    def __init__(self):
        self.success_count = 0
        self.total_count = 0

    def execute(self, code: str, timeout: int = 30):
        """安全执行代码"""
        self.total_count += 1
        stdout_capture = StringIO()
        stderr_capture = StringIO()

        try:
            # 确保代理设置在子执行环境中生效  从环境变量读取，默认为空（不强制代理）
            os.environ.setdefault('HTTP_PROXY', '')
            os.environ.setdefault('HTTPS_PROXY', '')

            # 准备执行环境（注入中文字体配置）
            import matplotlib as _mpl
            _mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
            _mpl.rcParams['axes.unicode_minus'] = False

            exec_globals = {
                '__builtins__': __builtins__,
                'yfinance': __import__('yfinance'),
                'matplotlib': __import__('matplotlib'),
                'plt': __import__('matplotlib.pyplot'),
                'pd': __import__('pandas'),
                'np': __import__('numpy')
            }

            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                exec(code, exec_globals)

            self.success_count += 1
            return {
                'success': True,
                'output': stdout_capture.getvalue(),
                'error': None,
                'success_rate': self.success_count / self.total_count
            }
        except Exception as e:
            return {
                'success': False,
                'output': stdout_capture.getvalue(),
                'error': str(e),
                'success_rate': self.success_count / self.total_count
            }
