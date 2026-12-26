"""Local demo server:  python -m uvicorn demo.server:app --port 8000  (run from the repo root)."""
import os
import sys

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from federation import Demo, THRESHOLD, N_SLOTS, STATE_DIR  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
app = FastAPI(title="Federated keystroke demo (offline)")
demo = Demo()
BOOT = demo.prepare()


class Samples(BaseModel):
    samples: List[List[float]]


class Fed(BaseModel):
    sigma: float = 0.0
    secagg: bool = False
    rounds: int = 30


class Verify(BaseModel):
    sample: List[float]
    threshold: Optional[float] = THRESHOLD


def check31(s):
    if len(s) != 31 or any(v != v or v < -0.5 or v > 5 for v in s):
        raise HTTPException(400, "sample must have 31 plausible timings in seconds")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/api/state")
def state():
    b = demo.banks[0]
    return {"boot": BOOT, "enrolled": 0 if b.enrolled is None else len(b.enrolled),
            "federated": demo.fed_info, "slots": N_SLOTS, "threshold": THRESHOLD,
            "bank_users": {n.name: int(len(set(n._y.tolist()))) for n in demo.banks}}


@app.post("/api/enrol")
def enrol(body: Samples):
    for s in body.samples:
        check31(s)
    with demo.lock:
        return demo.enrol(body.samples)


@app.post("/api/federate")
def federate(body: Fed):
    if not (0 <= body.sigma <= 1 and 1 <= body.rounds <= 60):
        raise HTTPException(400, "sigma in [0,1], rounds in [1,60]")
    with demo.lock:
        try:
            return demo.federate(body.sigma, body.secagg, body.rounds)
        except ValueError as e:
            raise HTTPException(400, str(e))


@app.post("/api/verify")
def verify(body: Verify):
    check31(body.sample)
    with demo.lock:
        return demo.verify(body.sample, body.threshold)


@app.get("/api/fallback/enrolment")
def fb_enrol():
    return {"samples": demo.persona_enrolment(20), "note": "pre-recorded CMU subject held out of all banks"}


@app.get("/api/fallback/genuine")
def fb_genuine():
    return {"sample": demo.persona_genuine(), "note": "pre-recorded, same sitting as the fallback enrolment"}


@app.get("/api/fallback/impostor")
def fb_impostor(bank: Optional[str] = None):
    return demo.impostor(bank)


@app.post("/api/reset")
def reset():
    with demo.lock:
        demo.reset()
    return {"ok": True}
