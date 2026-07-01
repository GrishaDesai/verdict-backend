from typing import List, Literal
from pydantic import BaseModel


class TriageRequest(BaseModel):
    messages: List[str]


class StartJobResponse(BaseModel):
    job_id: str
    total_messages: int


class TriageFlags(BaseModel):
    needs_human: bool
    low_confidence: bool
    non_english: bool
    injection_detected: bool


class TriageResult(BaseModel):
    id: str
    message: str
    category: str
    priority: str
    summary: str
    suggested_action: str
    confidence: float
    sentiment: str
    reasoning: str
    flags: TriageFlags
    processing_time_ms: int


class JobStatusResponse(BaseModel):
    job_id: str
    status: Literal["processing", "completed", "failed"]
    total_messages: int
    completed_messages: int
    results: List[TriageResult]