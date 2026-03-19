"""系统配置"""
import os

# 代理设置（用于访问 Yahoo Finance）
_PROXY = "http://127.0.0.1:7897"
os.environ['HTTP_PROXY'] = _PROXY
os.environ['HTTPS_PROXY'] = _PROXY

# Ollama 配置  从环境变量读取，默认为空（不强制代理）
OLLAMA_BASE_URL = ""
MODEL_NAME = "deepseek-r1:8b"

# Chroma 配置
CHROMA_DB_PATH = "./chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# 微调模型路径
FINETUNED_MODEL_PATH = "./models/deepseek-r1-lora"

# 数据缓存
CACHE_DIR = "./data/cache"
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(CHROMA_DB_PATH, exist_ok=True)
