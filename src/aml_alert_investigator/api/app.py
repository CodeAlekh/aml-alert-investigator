"""The analyst's API.

To run: uv run --env-file .env fastapi dev src/aml_alert_investigator/api/app.py

http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Literal

import anthropic
import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, StringConstraints

from aml_alert_investigator.agents.agent import SONNET_5_6
from aml_alert_investigator.api.service import CaseNotFound, NotAllowed, TriageService
from aml_alert_investigator.data.loading import PROCESSED_DIR, load_accounts, load_transactions
from aml_alert_investigator.workflow.triage import Resources

WORKFLOW_DB = PROCESSED_DIR / "triage.sqlite"

Status = Literal["new", "unfinished", "waiting", "closed", "escalated"]
Rule = Literal["FAN_IN_48H", "FAN_OUT_48H", "RAPID_MOVEMENT_24H"]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Decision(BaseModel):
    decision: Literal["close", "escalate"]
    reason: Text
    decided_by: Text


@asynccontextmanager
async def lifespan(app: FastAPI):
    resources = Resources(
        tx=load_transactions(),
        accounts=load_accounts(),
        alerts=pd.read_parquet(PROCESSED_DIR / "alerts.parquet"),
        client=anthropic.Anthropic(max_retries=2, timeout=300),
        model=SONNET_5_6,
    )
    cases = pd.read_parquet(PROCESSED_DIR / "cases.parquet")
    test_case_ids = set(pd.read_parquet(PROCESSED_DIR / "eval_test.parquet")["case_id"])
    with SqliteSaver.from_conn_string(str(WORKFLOW_DB)) as checkpointer:
        app.state.service = TriageService(cases, test_case_ids, resources, checkpointer)
        yield

app = FastAPI(title="AML Alert Investigator", lifespan=lifespan)

@app.exception_handler(CaseNotFound)
def not_found(request: Request, e: CaseNotFound):
    return JSONResponse(status_code=404, content={"detail": str(e)})


@app.exception_handler(NotAllowed)
def not_allowed(request: Request, e: NotAllowed):
    return JSONResponse(status_code=409, content={"detail": str(e)})


@app.get("/cases")
def list_cases(
    request: Request,
    status: Status | None = None,
    rule: Rule | None = None,
    day: date | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0
) -> dict:
    day_text = day.isoformat() if day else None
    return request.app.state.service.list_cases(status, rule, day_text, limit, offset)


@app.get("/cases/{case_id}")
def get_case(request: Request, case_id: int) -> dict:
    return request.app.state.service.get_case(case_id)


@app.get("/cases/{case_id}/evidence/{evidence_id}")
def get_evidence(request: Request, case_id: int, evidence_id: str) -> dict:
    return request.app.state.service.get_evidence(case_id, evidence_id)


@app.post("/cases/{case_id}/start")
def start_case(request: Request, case_id: int) -> dict:
    return request.app.state.service.start(case_id)


@app.post("/cases/{case_id}/decision")
def decide_case(request: Request, case_id: int, body: Decision) -> dict:
    return request.app.state.service.decide(case_id, body.decision, body.reason, body.decided_by)
