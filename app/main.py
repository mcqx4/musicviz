"""
MusicViz — Music Story Video Generator
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routers.video import router as video_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Microservice for generating beautiful story videos from audio tracks. "
        "Upload a track with cover art and metadata, get a branded video "
        "with an animated equalizer. "
        "Author: Artem Protasov"
    ),
    contact={"name": "Artem Protasov", "url": "https://art-proto.com"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(video_router)


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": settings.app_name, "version": settings.app_version}
