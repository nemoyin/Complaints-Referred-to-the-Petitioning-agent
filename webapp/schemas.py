from __future__ import annotations

from pydantic import BaseModel, Field


class TaskCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = ""


class WarningInput(BaseModel):
    entity_similarity: float = Field(ge=0.0, le=1.0, description="被投诉主体相似度")
    demand_similarity: float = Field(ge=0.0, le=1.0, description="诉求相似度")
    event_similarity: float = Field(ge=0.0, le=1.0, description="事件事实相似度")


class ReportGenerateRequest(BaseModel):
    """Request to generate enhanced analysis report from filtered match pairs."""
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="event_similarity最小阈值")
    pair_ids: list[str] | None = Field(None, description="指定匹配对ID列表，None表示使用全部高于阈值的匹配对")


class InferenceRequest(BaseModel):
    """Request to start async inference with optional model selection."""
    model_name: str = Field(default="", description="模型名称，空字符串使用默认降级链（任务模型→预训练→加权评分）")


class SinglePredictRequest(BaseModel):
    """Request to predict conversion probability for a single complaint."""
    complaint_text: str = Field(min_length=1, max_length=10000, description="投诉文本内容")
    model_name: str = Field(default="", description="模型名称，空字符串使用默认启发式模型")


class BatchPredictRequest(BaseModel):
    """Request to batch predict for multiple complaints."""
    complaints: list[SinglePredictRequest] = Field(min_length=1, max_length=500)
