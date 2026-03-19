"""Deepseek-R1 LoRA 微调"""
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, PPOTrainer, PPOConfig
from datasets import Dataset
import torch

class FineTuner:
    def __init__(self, base_model: str = "deepseek-ai/deepseek-r1-distill-qwen-1.5b"):
        self.base_model = base_model
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)

    def prepare_dataset(self):
        """构建金融代码生成数据集"""
        data = [
            {"prompt": "获取AAPL最近1个月股价", "code": "import yfinance as yf\ndata = yf.download('AAPL', period='1mo')\nprint(data.tail())"},
            {"prompt": "绘制TSLA价格走势图", "code": "import yfinance as yf\nimport matplotlib.pyplot as plt\ndata = yf.download('TSLA', period='3mo')\ndata['Close'].plot()\nplt.savefig('tsla.png')"},
            {"prompt": "计算MSFT的移动平均线", "code": "import yfinance as yf\ndata = yf.download('MSFT', period='6mo')\ndata['MA20'] = data['Close'].rolling(20).mean()\nprint(data[['Close', 'MA20']].tail())"}
        ]
        return Dataset.from_list(data)

    def sft_train(self, output_dir: str = "./models/deepseek-r1-lora"):
        """SFT 监督微调"""
        model = AutoModelForCausalLM.from_pretrained(self.base_model, torch_dtype=torch.float16)

        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            task_type=TaskType.CAUSAL_LM
        )

        model = get_peft_model(model, lora_config)
        dataset = self.prepare_dataset()

        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset,
            tokenizer=self.tokenizer,
            max_seq_length=512
        )

        trainer.train()
        model.save_pretrained(output_dir)
        return output_dir

    def reward_function(self, code: str, execution_result: dict):
        """自动奖励函数"""
        reward = 0.0
        if execution_result['success']:
            reward += 1.0
        if 'yfinance' in code:
            reward += 0.2
        if 'plt.savefig' in code or 'print' in code:
            reward += 0.3
        return reward
