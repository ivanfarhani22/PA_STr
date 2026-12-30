from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.database import init_db
from app.routers.predictions import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="RunReady MVP", version="1.0.0", lifespan=lifespan)
static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")
figures_dir = Path(__file__).resolve().parents[1] / "reports" / "figures"
app.mount("/figures", StaticFiles(directory=figures_dir), name="figures")
app.include_router(router)


@app.get("/")
def index():
    return FileResponse(
        static_dir / "index.html",
        headers={"Cache-Control": "no-store"},
    )
