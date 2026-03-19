"""RAG 向量知识库"""
import chromadb
from chromadb.config import Settings
from config import CHROMA_DB_PATH, EMBEDDING_MODEL

class RAGStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        self.collection = self.client.get_or_create_collection(
            name="financial_knowledge",
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(self, texts: list, metadatas: list):
        """添加文档到向量库"""
        ids = [f"doc_{i}" for i in range(len(texts))]
        self.collection.add(documents=texts, metadatas=metadatas, ids=ids)

    def query(self, query_text: str, n_results: int = 3):
        """检索相关文档"""
        results = self.collection.query(query_texts=[query_text], n_results=n_results)
        return results['documents'][0] if results['documents'] else []

    def init_knowledge_base(self):
        """初始化金融知识库"""
        docs = [
            "市盈率(PE)=股价/每股收益，用于评估股票估值水平",
            "MACD指标通过快慢均线交叉判断买卖时机",
            "成交量放大配合价格上涨通常是强势信号",
            "财报季通常在每季度结束后1-2个月公布",
            "技术分析关注价格走势，基本面分析关注公司价值"
        ]
        metas = [{"type": "术语"}, {"type": "指标"}, {"type": "技术"}, {"type": "政策"}, {"type": "方法"}]
        self.add_documents(docs, metas)
