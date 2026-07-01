from fastapi import APIRouter
from api.routes.triage import router as triage_router

router = APIRouter(prefix="/api")
router.include_router(triage_router)