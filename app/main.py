from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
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


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    svg_icon = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="%23087e83"><path d="M13.5 5.5c1.1 0 2-.9 2-2s-.9-2-2-2-2 .9-2 2 .9 2 2 2zM9.8 8.9L7 23h2.1l1.8-8 2.1 2v6h2v-7.5l-2.1-2 .6-3C14.8 12 16.8 13 19 13v-2c-2.2 0-4.1-1.3-4.9-3.2l-1-2.3c-.4-.9-1.3-1.5-2.3-1.5-.3 0-.6 0-.9.1L5 5.3V9h2V6.3l2.8 1.2z"/></svg>'
    return Response(content=svg_icon, media_type="image/svg+xml")
