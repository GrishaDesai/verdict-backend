import asyncio
from typing import Dict, List, Optional, Tuple

from llm_service import classify_batch
from models import JobStatusResponse

CHUNK_SIZE = 5
MAX_CONCURRENT_BATCHES = 3  # how many batches of 5 can be in flight to the LLM at once

_jobs: Dict[str, dict] = {}
_semaphore = asyncio.Semaphore(MAX_CONCURRENT_BATCHES)


def _chunk(items: List, size: int) -> List[List]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def create_job(job_id: str, messages: List[str]) -> None:
    _jobs[job_id] = {
        "job_id": job_id,
        "status": "processing",
        "total_messages": len(messages),
        "completed_messages": 0,
        "results": [],
        "messages": messages,
    }


def get_job(job_id: str) -> Optional[JobStatusResponse]:
    job = _jobs.get(job_id)
    if job is None:
        return None
    return JobStatusResponse(
        job_id=job["job_id"],
        status=job["status"],
        total_messages=job["total_messages"],
        completed_messages=job["completed_messages"],
        results=job["results"],
    )


async def _process_batch(job_id: str, batch: List[Tuple[str, str]]) -> None:
    async with _semaphore:
        batch_results = await classify_batch(batch)
    job = _jobs[job_id]
    job["results"].extend(batch_results)
    job["completed_messages"] += len(batch_results)


async def run_job(job_id: str) -> None:
    """Splits the job's messages into batches of 5 and processes them concurrently
    (bounded by MAX_CONCURRENT_BATCHES), one LLM call per batch."""
    job = _jobs[job_id]
    messages = job["messages"]
    indexed = [(f"msg-{i}", msg) for i, msg in enumerate(messages)]
    batches = _chunk(indexed, CHUNK_SIZE)

    try:
        await asyncio.gather(*[_process_batch(job_id, batch) for batch in batches])
        # Batches can finish out of order; restore original message order.
        job["results"].sort(key=lambda r: int(r["id"].split("-")[1]))
        job["status"] = "completed"
    except Exception:
        job["status"] = "failed"