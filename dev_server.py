"""Run the whole site locally (API + the static files in public/) without the Vercel CLI.

    python dev_server.py        then open http://localhost:8000

On Vercel this file is not used: Vercel serves public/ from its CDN and runs app.py.
"""

from __future__ import annotations

import os

import uvicorn
from fastapi.staticfiles import StaticFiles

from app import PUBLIC_DIR, app

# Mounted last, so every /api/* route above keeps priority.
app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True), name="public")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
