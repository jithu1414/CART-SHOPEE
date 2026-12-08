import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import REQUESTS, router
from app.api.universal_routes import router as universal_router
from app.core.config import ALLOWED_ORIGINS
from app.db import migrate_schema
from app import models

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("cartsense")


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Initializing database with %s ORM mappings", len(models.__all__))
    migrate_schema()
    yield


app = FastAPI(
    title="CartSense AI",
    description="Synthetic cart-abandonment analytics, model predictions, and nudge scenario estimation.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["*"],
)


@app.middleware("http")
async def track_requests(request: Request, call_next):
    started = time.perf_counter()
    REQUESTS["total"] += 1
    try:
        response = await call_next(request)
    except Exception:
        REQUESTS["errors"] += 1
        logger.exception("Unhandled request error on %s", request.url.path)
        raise
    duration = (time.perf_counter() - started) * 1000
    REQUESTS["latencies_ms"].append(duration)
    if len(REQUESTS["latencies_ms"]) > 1000:
        del REQUESTS["latencies_ms"][:-1000]
    if response.status_code >= 400:
        REQUESTS["errors"] += 1
    response.headers["X-Process-Time-Ms"] = f"{duration:.2f}"
    return response


app.include_router(router)
app.include_router(universal_router)

