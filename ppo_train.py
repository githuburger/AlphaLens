"""PPO 强化学习微调"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from executor import CodeExecutor
from dataset import FINANCIAL_DATASET

class PPOFineTuner:
    def __init__(self, sft_model_path: str = "./models/deepseek-r1-lora"):
        self.model_path = sft_model_path
        self.executor = CodeExecutor()

    def reward_fn(self, code: str) -> float:
        """自动奖励函数：执行成功+质量评分"""
        result = self.executor.execute(code)
        reward = 0.0

        # 执行成功奖励
        if result['success']:
            reward += 1.0

        # 代码质量奖励
        if 'yfinance' in code or 'yf.' in code:
            reward += 0.2
        if 'matplotlib' in code or 'plt.' in code:
            reward += 0.2
        if 'savefig' in code:
            reward += 0.1
        if len(code.strip().split('\n')) >= 3:
            reward += 0.1

        # 惩罚空代码或异常
        if not code.strip():
            reward -= 1.0
        if result['error'] and 'SyntaxError' in str(result['error']):
            reward -= 0.5

        return reward

    def train(self, num_epochs: int = 3):
        """PPO 训练循环"""
        config = PPOConfig(
            model_name=self.model_path,
            learning_rate=1e-5,
            batch_size=4,
            mini_batch_size=2,
            gradient_accumulation_steps=2,
            optimize_cuda_cache=True,
        )

        tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        model = AutoModelForCausalLMWithValueHead.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16
        )

        ppo_trainer = PPOTrainer(config=config, model=model, tokenizer=tokenizer)

        for epoch in range(num_epochs):
            for sample in FINANCIAL_DATASET:
                query = sample['prompt']
                ref_code = sample['code']

                # 编码输入
                inputs = tokenizer(query, return_tensors='pt')
                query_tensor = inputs['input_ids'][0]

                # 生成响应
                response_tensor = ppo_trainer.generate(
                    query_tensor,
                    max_new_tokens=256,
                    do_sample=True,
                    temperature=0.7
                )

                # 解码生成的代码
                generated = tokenizer.decode(response_tensor[0], skip_special_tokens=True)
                code_part = generated[len(query):].strip()

                # 计算奖励
                reward = self.reward_fn(code_part)
                reward_tensor = torch.tensor([reward])

                # PPO 更新
                ppo_trainer.step([query_tensor], [response_tensor[0]], [reward_tensor])

            print(f"Epoch {epoch+1}/{num_epochs} done | "
                  f"Success rate: {self.executor.success_count}/{self.executor.total_count}")

        model.save_pretrained("./models/deepseek-r1-ppo")
        print("PPO model saved to ./models/deepseek-r1-ppo")

if __name__ == "__main__":
    trainer = PPOFineTuner()
    trainer.train()
