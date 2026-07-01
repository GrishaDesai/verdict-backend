import asyncio
import json
import uuid
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from api.services.llm_service import classify_message

router = APIRouter()

BATCH_CONCURRENCY = 5
jobs: dict[str, dict] = {}


class TriageRequest(BaseModel):
    messages: list[str]


class TriageJobResponse(BaseModel):
    job_id: str
    total_messages: int


@router.post("/triage", response_model=TriageJobResponse)
async def start_triage_job(payload: TriageRequest):
    if not payload.messages:
        raise HTTPException(status_code=400, detail="messages cannot be empty")

    job_id = str(uuid.uuid4())
    queue: asyncio.Queue = asyncio.Queue()

    jobs[job_id] = {"total": len(payload.messages), "results": [], "queue": queue, "done": False}
    print(f"Started job {job_id} with {len(payload.messages)} messages")

    asyncio.create_task(_run_batch(job_id, payload.messages, queue))

    return TriageJobResponse(job_id=job_id, total_messages=len(payload.messages))


async def _run_batch(job_id: str, messages: list[str], queue: asyncio.Queue):
    print(f"Running batch for job {job_id}")
    semaphore = asyncio.Semaphore(BATCH_CONCURRENCY)

    async def process_one(index: int, message: str):
        async with semaphore:
            result = await classify_message(f"{job_id}_{index}", message)
            jobs[job_id]["results"].append(result)
            await queue.put(result)

    await asyncio.gather(*(process_one(i, m) for i, m in enumerate(messages)))
    jobs[job_id]["done"] = True
    await queue.put(None)


@router.get("/stream/{job_id}")
async def stream_triage_results(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="job not found")

    queue: asyncio.Queue = jobs[job_id]["queue"]

    async def event_generator():
        while True:
            item = await queue.get()
            if item is None:
                yield "event: done\ndata: {}\n\n"
                break
            yield f"event: result\ndata: {json.dumps(item)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/results/{job_id}")
async def get_job_results(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="job not found")
    print(jobs[job_id]["results"])
    return jobs[job_id]["results"]