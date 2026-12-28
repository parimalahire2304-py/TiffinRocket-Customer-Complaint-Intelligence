"""Root ASGI entrypoint exposing the TiffinRocket FastAPI application.

The legacy Streamlit UI has been completely removed and replaced by the FastAPI
backend (`backend/app/main.py`) and React + Vite + TypeScript frontend (`frontend/`).
"""
import sys

from backend.app.main import app  # noqa: F401

__all__ = ["app"]


def main() -> None:
    print(
        "The legacy Streamlit entry point has been replaced by FastAPI + React.\n"
        "Run the TiffinRocket website locally instead:\n"
        "  .\\start.ps1\n"
        "Or manually:\n"
        "  1. Backend : cd backend && uvicorn app.main:app --reload\n"
        "  2. Frontend: cd frontend && npm run dev\n"
        "See README.md for full setup instructions.",
        file=sys.stderr,
    )
    raise SystemExit(1)


if __name__ == "__main__":
    main()
