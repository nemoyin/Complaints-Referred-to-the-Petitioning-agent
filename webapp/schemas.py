from __future__ import annotations

from pydantic import BaseModel, Field


class TaskCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = ""


class WarningInput(BaseModel):
    entity_similarity: float = Field(ge=0.0, le=1.0, description="被投诉主体相似度")
    demand_similarity: float = Field(ge=0.0, le=1.0, description="诉求相似度")
    event_similarity: float = Field(ge=0.0, le=1.0, description="事件事实相似度")
