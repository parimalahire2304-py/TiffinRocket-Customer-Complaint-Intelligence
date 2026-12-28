"""FastAPI application entry point for TiffinRocket Customer Complaint Intelligence."""
from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Ensure the project root is importable so `reviews` can be imported directly without duplication.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router as api_router
from app.config import CORS_ORIGINS
from app.services.dataset_store import get_dataset_store

logger = logging.getLogger("tiffinrocket.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload model & default dataset once per backend process.
    get_dataset_store()
    yield


app = FastAPI(
    title="TiffinRocket — Customer Complaint Intelligence API",
    description="Backend API exposing multilingual complaint classification, dynamic CSV dataset management, analytics, and weekly reporting.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled server error: %s", type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected server error occurred. Please try again."},
    )


app.include_router(api_router)


@app.get("/")
def root() -> dict:
    return {
        "service": "TiffinRocket Customer Complaint Intelligence API",
        "docs": "/docs",
        "health": "/api/health",
    }
