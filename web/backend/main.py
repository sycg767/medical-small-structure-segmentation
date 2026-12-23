"""FastAPI entrypoint for MicroSeg Studio."""

import argparse
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from web.app import auto_prompt as web_auto_prompt
from web.app import decode, png_uri
from web.backend import services
from web.backend.settings import settings

app = FastAPI(title="MicroSeg Studio API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PreviewRequest(BaseModel):
    image: str


class AutoPromptRequest(BaseModel):
    task: str
    image: str


class SegmentRequest(BaseModel):
    task: str
    model: str
    image: str
    gt: str | None = None
    boxes: list[list[int]] = Field(default_factory=list)
    prompt_source: str = "manual"


class CompareRequest(BaseModel):
    task: str
    image: str
    gt: str | None = None
    boxes: list[list[int]] = Field(default_factory=list)
    prompt_source: str = "manual"
    models: list[str] | None = None


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return services.get_health(settings.device, settings.allow_mock)


@app.get("/api/datasets")
def api_datasets() -> dict[str, Any]:
    return {"datasets": services.get_datasets()}


@app.get("/api/datasets/{task_id}/samples")
def api_dataset_samples(
    task_id: str,
    split: str = Query("test", pattern="^(train|val|test)$"),
    offset: int = Query(0, ge=0),
    limit: int = Query(24, ge=1, le=100),
) -> dict[str, Any]:
    try:
        return services.get_dataset_samples(task_id, split=split, offset=offset, limit=limit)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.get("/api/datasets/{task_id}/samples/{sample_id}")
def api_load_sample(task_id: str, sample_id: str, split: str = Query("test")) -> dict[str, Any]:
    try:
        return services.load_dataset_sample(task_id, sample_id, split=split)
    except (ValueError, OSError) as err:
        raise HTTPException(status_code=404, detail=str(err)) from err


@app.get("/api/datasets/{task_id}/samples/{sample_id}/thumb")
def api_sample_thumb(task_id: str, sample_id: str, split: str = Query("test")) -> Response:
    try:
        data = services.get_sample_thumbnail(task_id, sample_id, split=split)
        return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})
    except (ValueError, OSError) as err:
        raise HTTPException(status_code=404, detail=str(err)) from err


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    return {"models": services.get_models(settings.allow_mock)}


@app.post("/api/preview")
def api_preview(req: PreviewRequest) -> dict[str, Any]:
    try:
        pixels = decode(req.image)
        return {"image_png": png_uri(pixels), "width": int(pixels.shape[1]), "height": int(pixels.shape[0])}
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.post("/api/auto-prompt")
def api_auto_prompt(req: AutoPromptRequest) -> dict[str, Any]:
    try:
        return services.run_auto_prompt(req.task, req.image)
    except (ValueError, KeyError, OSError) as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.post("/api/segment")
def api_segment(req: SegmentRequest) -> dict[str, Any]:
    try:
        return services.run_segment(req.model_dump(), settings.device, settings.allow_mock)
    except (ValueError, OSError, RuntimeError, ImportError) as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.post("/api/compare")
def api_compare(req: CompareRequest) -> dict[str, Any]:
    try:
        return services.run_compare(req.model_dump(), settings.device, settings.allow_mock)
    except (ValueError, OSError, RuntimeError, ImportError) as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.get("/api/runs")
def api_runs() -> dict[str, Any]:
    return {"runs": services.list_recent_runs()}


@app.get("/api/export/{run_id}")
def api_export(run_id: str) -> JSONResponse:
    run = services.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="未找到该次推理记录")
    metadata = {k: v for k, v in run.items() if k not in {"mask_png", "gt_png"}}
    return JSONResponse(content=metadata)


@app.get("/api/benchmarks")
def api_benchmarks() -> dict[str, Any]:
    return services.get_benchmarks()


def _mount_frontend() -> None:
    dist = settings.frontend_dist
    assets = dist / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")

    @app.get("/{full_path:path}")
    def spa_fallback(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        index_html = dist / "index.html"
        if index_html.is_file():
            return FileResponse(str(index_html))
        return JSONResponse({"message": "Frontend not built yet. Run `npm run dev` in web/frontend/."})


_mount_frontend()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run MicroSeg Studio FastAPI server.")
    parser.add_argument("--device", default=settings.device)
    parser.add_argument("--host", default=settings.host)
    parser.add_argument("--port", type=int, default=settings.port)
    parser.add_argument("--no-mock", action="store_true")
    args = parser.parse_args()
    settings.device = args.device
    settings.allow_mock = not args.no_mock
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
