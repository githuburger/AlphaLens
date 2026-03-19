"""Pydantic 数据模型"""
from pydantic import BaseModel, Field
from typing import List, Optional

class StockQuery(BaseModel):
    """股票查询请求"""
    symbol: str = Field(..., description="股票代码")
    query_type: str = Field(..., description="查询类型: price/analysis/forecast")
    time_range: Optional[str] = Field("1mo", description="时间范围")

class CodeTask(BaseModel):
    """代码生成任务"""
    task_description: str
    required_data: List[str]
    code: Optional[str] = None

class AnalysisResult(BaseModel):
    """分析结果"""
    symbol: str
    analysis: str
    code_executed: bool
    chart_path: Optional[str] = None
    metrics: dict = Field(default_factory=dict)
