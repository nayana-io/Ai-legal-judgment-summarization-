from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import EvalRun
from app.db.session import get_db
from app.schemas.api import EvalRunIn, EvalRunOut
from app.services.evaluation.runner import execute_run

router = APIRouter(prefix="/api/eval", tags=["evaluation"])
_CHARTS = {"rouge.png", "retrieval.png", "hallucination.png"}


def _out(run: EvalRun) -> EvalRunOut:
    out = EvalRunOut.model_validate(run)
    if run.report_dir:
        out.charts = sorted(n for n in _CHARTS if (Path(run.report_dir) / n).exists())
    return out


@router.post("/run", response_model=EvalRunOut, status_code=202)
def start(body: EvalRunIn, background: BackgroundTasks, db: Session = Depends(get_db)):
    run = EvalRun(suite="+".join(body.suites), status="queued", params=body.model_dump())
    db.add(run)
    db.commit()
    db.refresh(run)
    if get_settings().ingest_mode == "sync":
        execute_run(run.id)
        db.refresh(run)
    else:
        background.add_task(execute_run, run.id)
    return _out(run)


@router.get("/runs", response_model=list[EvalRunOut])
def list_runs(db: Session = Depends(get_db)):
    return [_out(r) for r in db.scalars(select(EvalRun).order_by(EvalRun.id.desc()).limit(30))]


@router.get("/runs/{run_id}", response_model=EvalRunOut)
def get_run(run_id: int, db: Session = Depends(get_db)):
    run = db.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(404, "Run not found")
    return _out(run)


@router.get("/runs/{run_id}/report")
def report(run_id: int, db: Session = Depends(get_db)):
    run = db.get(EvalRun, run_id)
    if run is None or not run.report_dir or not (Path(run.report_dir) / "report.md").exists():
        raise HTTPException(404, "Report not available")
    return FileResponse(Path(run.report_dir) / "report.md", media_type="text/markdown")


@router.get("/runs/{run_id}/charts/{name}")
def chart(run_id: int, name: str, db: Session = Depends(get_db)):
    run = db.get(EvalRun, run_id)
    if name not in _CHARTS or run is None or not run.report_dir or not (Path(run.report_dir) / name).exists():
        raise HTTPException(404, "Chart not available")
    return FileResponse(Path(run.report_dir) / name, media_type="image/png")
