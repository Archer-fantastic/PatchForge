"""FastAPI service exposing Light-MLLMAD over HTTP.

Endpoints:
    GET  /health
    GET  /categories
    POST /categories/register       (multipart: image + form fields)
    DELETE /categories/{category_id}
    POST /inspect/{category_id}     (multipart: image)
    POST /stations/bind
    POST /stations/{station_id}/inspect
"""
from __future__ import annotations

import argparse
import base64
import io
import os
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .. import __version__
from ..core import MultiCategoryDetector, StationBinding
from ..core.prototype_manager import PrototypeManager
from ..utils.config import load_config
from ..utils.visualization import overlay_heatmap
from .schemas import (
    CategoriesResponse, CategoryDetailResponse, CategoryInfo, HealthResponse,
    InspectResponse, RegisterResponse, StationBindRequest,
    ThresholdUpdateRequest, ThresholdUpdateResponse,
)


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
class _AppState:
    detector: Optional[MultiCategoryDetector] = None
    stations: Optional[StationBinding] = None
    config_path: Optional[str] = None
    prototype_dir: Optional[str] = None


_state = _AppState()


def create_app(config_path: Optional[str] = None,
               prototype_dir: Optional[str] = None) -> FastAPI:
    """Build a FastAPI app with a lazily-initialized detector.

    The detector is built on first request (or eagerly in main()) so that
    importing this module never triggers a heavy model download.
    """
    app = FastAPI(
        title="Light-MLLMAD Inspection Service",
        version=__version__,
        description="Multi-category industrial anomaly detection over HTTP.",
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )

    # ----------------------------------------------------------- static UI
    # Serve the bundled web console (index.html + styles.css + app.js) so users
    # can test the detector visually from a browser at http://host:port/.
    _STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
    if os.path.isdir(_STATIC_DIR):
        app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")

        @app.get("/", include_in_schema=False)
        def _index():
            return FileResponse(os.path.join(_STATIC_DIR, "index.html"))

    _state.config_path = config_path
    _state.prototype_dir = prototype_dir

    def _ensure_loaded():
        if _state.detector is None:
            cfg = load_config(_state.config_path)
            load_from = _state.prototype_dir or cfg.storage.prototype_dir
            _state.detector = MultiCategoryDetector(cfg, load_prototypes_from=load_from)
            _state.stations = StationBinding(_state.detector)
        return _state.detector

    # ----------------------------------------------------------- routes
    @app.get("/health", response_model=HealthResponse)
    def health():
        det = _ensure_loaded()
        return HealthResponse(
            status="ok",
            device=str(det.device),
            num_categories=len(det.list_categories()),
            num_stations=len(_state.stations.list_stations()) if _state.stations else 0,
            version=__version__,
            threshold_quantile=float(det.config.prototype.threshold_quantile),
            threshold_min=float(det.config.prototype.threshold_min),
            threshold_max=float(det.config.prototype.threshold_max),
        )

    @app.get("/categories", response_model=CategoriesResponse)
    def list_categories():
        det = _ensure_loaded()
        out: List[CategoryInfo] = []
        for cat in det.list_categories():
            meta = det.proto_manager.get_metadata(cat) or {}
            prompt = meta.get("prompt", "normal")
            thr = meta.get("threshold", det.config.prototype.default_threshold)
            src = meta.get("threshold_source", "manual")
            n = meta.get("num_samples", 0)
            out.append(CategoryInfo(category_id=cat, prompt=prompt,
                                    threshold=thr, threshold_source=src,
                                    num_samples=n))
        return CategoriesResponse(categories=out, total=len(out))

    @app.get("/categories/{category_id}", response_model=CategoryDetailResponse)
    def get_category(category_id: str):
        det = _ensure_loaded()
        meta = det.proto_manager.get_metadata(category_id)
        if not meta:
            raise HTTPException(404, f"Category {category_id!r} not registered.")
        return CategoryDetailResponse(
            category_id=category_id,
            prompt=meta.get("prompt", "normal"),
            threshold=meta.get("threshold", det.config.prototype.default_threshold),
            threshold_source=meta.get("threshold_source", "manual"),
            threshold_auto_stats=dict(meta.get("threshold_auto_stats", {})),
            num_samples=meta.get("num_samples", 0),
            has_memory_bank=bool(meta.get("has_memory_bank", False)),
            memory_size=int(meta.get("memory_size", 0)),
        )

    @app.put("/categories/{category_id}/threshold", response_model=ThresholdUpdateResponse)
    def update_threshold(category_id: str, req: ThresholdUpdateRequest):
        det = _ensure_loaded()
        try:
            new = det.set_threshold(category_id, req.threshold)
        except KeyError:
            raise HTTPException(404, f"Category {category_id!r} not registered.")
        return ThresholdUpdateResponse(
            category_id=category_id,
            threshold=float(new),
            threshold_source="manual",
            threshold_min=float(det.config.prototype.threshold_min),
            threshold_max=float(det.config.prototype.threshold_max),
        )

    @app.post("/categories/register", response_model=RegisterResponse)
    async def register_category(
        category_id: str = Form(...),
        prompt: str = Form("normal"),
        threshold: Optional[float] = Form(None),
        files: List[UploadFile] = File(...),
    ):
        det = _ensure_loaded()
        if not files:
            raise HTTPException(400, "At least one normal image is required.")
        images = [Image.open(io.BytesIO(await f.read())).convert("RGB") for f in files]
        det.register_category(category_id, images, prompt=prompt, threshold=threshold)
        meta = det.proto_manager.get_metadata(category_id) or {}
        return RegisterResponse(
            category_id=category_id, status="registered", prompt=prompt,
            threshold=meta.get("threshold", det.config.prototype.default_threshold),
            threshold_source=meta.get("threshold_source", "manual"),
            threshold_auto_stats=dict(meta.get("threshold_auto_stats", {})),
            num_samples=len(images),
        )

    @app.delete("/categories/{category_id}")
    def delete_category(category_id: str):
        det = _ensure_loaded()
        ok = det.remove_category(category_id)
        if not ok:
            raise HTTPException(404, f"Category {category_id!r} not found.")
        return {"status": "deleted", "category_id": category_id}

    @app.post("/categories/save")
    def save_all_categories():
        """持久化所有已注册品类到 prototypes/ 目录"""
        det = _ensure_loaded()
        saved = det.proto_manager.save_all(_state.prototype_dir)
        return {"status": "saved", "count": len(saved), "files": saved,
                "dir": _state.prototype_dir or det.config.storage.prototype_dir}

    @app.post("/categories/{category_id}/save")
    def save_category(category_id: str):
        """持久化单个品类到磁盘"""
        det = _ensure_loaded()
        if category_id not in det.list_categories():
            raise HTTPException(404, f"Category {category_id!r} not registered.")
        path = det.proto_manager.save(category_id, _state.prototype_dir)
        return {"status": "saved", "category_id": category_id,
                "file": str(path)}

    @app.post("/inspect/{category_id}", response_model=InspectResponse)
    async def inspect(
        category_id: str,
        file: UploadFile = File(...),
        return_heatmap: bool = Form(True),
    ):
        det = _ensure_loaded()
        if category_id not in det.list_categories():
            raise HTTPException(404, f"Category {category_id!r} not registered.")
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
        result = det.inspect(img, category_id=category_id, return_heatmap=return_heatmap)

        heatmap_b64: Optional[str] = None
        if return_heatmap:
            overlay = overlay_heatmap(img, result.heatmap)
            buf = io.BytesIO()
            Image.fromarray(overlay).save(buf, format="PNG")
            heatmap_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return InspectResponse(
            category_id=result.category_id,
            score=result.score,
            threshold=result.threshold,
            is_ok=result.is_ok,
            is_anomaly=result.is_anomaly,
            latency_ms=result.latency_ms,
            heatmap_png_b64=heatmap_b64,
        )

    @app.post("/stations/bind")
    def bind_station(req: StationBindRequest):
        det = _ensure_loaded()
        try:
            _state.stations.bind(req.station_id, req.category_id)
        except KeyError as e:
            raise HTTPException(404, str(e))
        return {"status": "bound", "station_id": req.station_id,
                "category_id": req.category_id}

    @app.post("/stations/{station_id}/inspect", response_model=InspectResponse)
    async def inspect_station(station_id: str, file: UploadFile = File(...)):
        _ensure_loaded()
        if station_id not in _state.stations.list_stations():
            raise HTTPException(404, f"Station {station_id!r} not bound.")
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
        result = _state.stations.inspect_station(station_id, img)
        overlay = overlay_heatmap(img, result.heatmap)
        buf = io.BytesIO()
        Image.fromarray(overlay).save(buf, format="PNG")
        return InspectResponse(
            category_id=result.category_id,
            score=result.score,
            threshold=result.threshold,
            is_ok=result.is_ok,
            is_anomaly=result.is_anomaly,
            latency_ms=result.latency_ms,
            heatmap_png_b64=base64.b64encode(buf.getvalue()).decode("ascii"),
        )

    return app


# ---------------------------------------------------------------------------
# CLI entry:  python -m light_mllmad.serving.app  --host 0.0.0.0 --port 8000
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Light-MLLMAD HTTP service")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", default=os.environ.get("LIGHT_MLLMAD_CONFIG"))
    parser.add_argument("--prototypes", default=os.environ.get("LIGHT_MLLMAD_PROTOTYPES"))
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    import uvicorn
    app = create_app(args.config, args.prototypes)
    uvicorn.run(app, host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
