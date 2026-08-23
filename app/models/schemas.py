"""
MusicViz — Pydantic Schemas
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.
"""
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class TaskStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class GenerateResponse(BaseModel):
    task_id: str
    status: TaskStatus
    message: str
    poll_url: str


class VideoResult(BaseModel):
    download_url: str
    file_size_mb: float
    duration_seconds: float
    resolution: str


class TaskResponse(BaseModel):
    task_id: str
    status: TaskStatus
    progress: int = Field(ge=0, le=100)
    created_at: datetime
    completed_at: Optional[datetime] = None
    result: Optional[VideoResult] = None
    error: Optional[str] = None
