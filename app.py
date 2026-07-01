import asyncio
import uuid

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from job_manager import create_job, get_job, run_job
from models import JobStatusResponse, StartJobResponse, TriageRequest

app = FastAPI(title="Triage Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to your frontend's origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# api.ts calls `${VITE_API_URL}/triage`, defaulting to http://localhost:8000/api
# so routes are mounted under /api to match.
router = APIRouter(prefix="/api")


@router.post("/triage", response_model=StartJobResponse)
async def start_triage(payload: TriageRequest) -> StartJobResponse:
    """Matches startTriageJob(): accepts { messages: string[] }, kicks off
    background batch processing (5 messages per LLM call), and immediately
    returns a job_id to poll via GET /api/triage/{job_id}."""
    if not payload.messages:
        raise HTTPException(status_code=400, detail="messages must be a non-empty list")

    job_id = str(uuid.uuid4())
    create_job(job_id, payload.messages)
    asyncio.create_task(run_job(job_id))

    return StartJobResponse(
        job_id=job_id,
        total_messages=len(payload.messages),
    )


@router.get("/triage/{job_id}", response_model=JobStatusResponse)
async def get_triage_status(job_id: str) -> JobStatusResponse:
    """Matches getTriageJob(): poll for progress and results as batches complete."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


app.include_router(router)