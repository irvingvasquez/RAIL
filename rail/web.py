"""FastAPI API + thin Jinja web UI for RAIL."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from rail.config import Config, load_config
from rail.pipeline import classify
from rail.schemas import RailResult

TEMPLATES_DIR = Path(__file__).parent / "templates"


class ClassifyRequest(BaseModel):
    description: str = Field(..., min_length=1)
    seed: int | None = None
    profile: str | None = None
    no_chief: bool = False


def _cfg_for_request(base: Config, body: ClassifyRequest) -> Config:
    overrides: dict[str, Any] = {}
    if body.seed is not None:
        overrides["seed"] = body.seed
    if body.profile in ("single", "hetero"):
        overrides["profile"] = body.profile
    return base.with_overrides(**overrides) if overrides else base


def run_classify_service(
    description: str,
    cfg: Config,
    *,
    no_chief: bool = False,
) -> RailResult:
    """Shared classify entry used by API and HTML form (single pipeline path)."""
    return classify(description.strip(), cfg, no_chief=no_chief)


def create_app(cfg: Config | None = None) -> FastAPI:
    if cfg is None:
        cfg = load_config()

    app = FastAPI(
        title="RAIL",
        description="Readiness Assessment via Independent LLM-experts",
        version="0.1.0",
    )
    app.state.rail_cfg = cfg
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        c: Config = app.state.rail_cfg
        ollama_ok = False
        detail = ""
        try:
            import ollama

            client = ollama.Client(host=c.host)
            client.list()
            ollama_ok = True
        except Exception as e:  # noqa: BLE001
            detail = str(e)
        return {
            "ok": ollama_ok,
            "ollama_host": c.host,
            "model": c.model,
            "dim_model": c.dim_model,
            "profile": c.profile,
            "seed": c.seed,
            "research_log": str(c.research_log_path),
            "detail": detail,
        }

    @app.post("/api/classify", response_model=RailResult)
    def api_classify(body: ClassifyRequest) -> RailResult:
        c = _cfg_for_request(app.state.rail_cfg, body)
        try:
            return run_classify_service(body.description, c, no_chief=body.no_chief)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(e)) from e

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        c: Config = app.state.rail_cfg
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "profile": c.profile,
                "seed": c.seed,
                "model": c.model,
            },
        )

    @app.post("/classify", response_class=HTMLResponse)
    def classify_form(
        request: Request,
        description: str = Form(...),
        seed: int | None = Form(None),
        profile: str | None = Form(None),
        no_chief: bool = Form(False),
    ) -> HTMLResponse:
        body = ClassifyRequest(
            description=description,
            seed=seed,
            profile=profile,
            no_chief=no_chief,
        )
        c = _cfg_for_request(app.state.rail_cfg, body)
        error = None
        result = None
        try:
            result = run_classify_service(description, c, no_chief=no_chief)
        except Exception as e:  # noqa: BLE001
            error = str(e)
        return templates.TemplateResponse(
            request,
            "result.html",
            {
                "result": result,
                "error": error,
                "description": description,
            },
        )

    return app


# Module-level app for `uvicorn rail.web:app`
app = create_app()
