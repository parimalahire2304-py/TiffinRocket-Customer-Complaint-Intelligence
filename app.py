"""Deprecated entry point notice.

The legacy Streamlit dashboard has been replaced by the FastAPI backend
(`backend/app/main.py`) and React + Vite + TypeScript frontend (`frontend/`).
See README.md for the current installation and startup commands.
"""
import sys


def main() -> None:
    print(
        "This legacy Streamlit entry point has been deprecated and removed.\n"
        "Run the TiffinRocket website instead:\n"
        "  1. Backend : cd backend && uvicorn app.main:app --reload\n"
        "  2. Frontend: cd frontend && npm run dev\n"
        "See README.md for full setup instructions.",
        file=sys.stderr,
    )
    raise SystemExit(1)


if __name__ == "__main__":
    main()
